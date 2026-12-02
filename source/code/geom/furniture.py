"""Neural chair seats and bookcase groups -> compact Cartesian templates.

No annotations, case identifiers, human ROIs, colour rules or detector model
are read here. The same thresholds apply to every prediction. Measured seats
are retained when thin legs were not scanned; four legs and ground extension
are explicit engineering assumptions, never neural completion or truth.
"""
from __future__ import annotations
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy import ndimage
from chair_fit import resolve_chair,apply_frozen_replacements
from chair_instances import split_seat_components
from table_supports import reconcile as reconcile_table_supports

EPS=1e-7
POLICY={
    'version':'neural_seat_and_storage_templates_v4_height_and_continuous_support',
    'sample_m':.03,'semantic_confidence_min':.55,'mean_confidence_min':.60,
    'chair_seat_height_m':[.27,.72],'horizontal_abs_nz_min':.55,
    'height_bin_m':.04,'height_window_half_m':.055,'seat_xy_connectivity_m':.06,
    'seat_xy_closing_cells':1,'seat_plane_points_min':24,
    'seat_dimension_m':[.25,1.05],'seat_area_max_m2':.75,
    'seat_observed_coverage_min':.30,'seat_neural_chair_fraction_min':.40,
    'nearby_table_max_xy_gap_m':1.,'seat_to_table_underside_clearance_cells':1,
    'storage_connectivity_m':.12,'storage_points_min':60,
    'storage_ground_gap_max_m':.85,'storage_height_extent_min_m':.60,
    'storage_vertical_point_fraction_min':.35,
    'storage_xy_dimension_m':[.20,3.50],'storage_max_xy_area_m2':6.,
}

def _sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def _b(x):return np.asarray(x['xb'] if isinstance(x,dict) else x,float).reshape(3,2)
def _vol(b):return float(np.prod(b[:,1]-b[:,0]))
def _overlap(a,b):return np.minimum(a[:,1],b[:,1])-np.maximum(a[:,0],b[:,0])
def _sample(p,step):return np.unique(np.floor(p/step).astype(np.int32),axis=0,return_index=True)[1] if len(p) else np.empty(0,int)
def _unit_normals(normals):
    value=np.asarray(normals,dtype=float)
    length=np.linalg.norm(value,axis=1)
    return np.divide(value,length[:,None],out=np.zeros_like(value),where=length[:,None]>1e-8)
def _components(p,step,minimum=1,closing=1):
    if not len(p):return []
    grid=np.floor(p/step).astype(np.int32);grid-=grid.min(0)
    shape=grid.max(0)+3;grid+=1
    if np.prod(shape,dtype=np.int64)>20_000_000:return []
    image=np.zeros(shape,bool);image[tuple(grid.T)]=True
    if closing>1:image=ndimage.binary_closing(image,structure=np.ones((closing,)*p.shape[1],bool))
    # A closing must never remove measured seeds along image edges.
    image[tuple(grid.T)]=True
    groups,_=ndimage.label(image,structure=np.ones((3,)*p.shape[1],bool))
    ids=groups[tuple(grid.T)];counts=np.bincount(ids)
    return [np.flatnonzero(ids==i) for i in sorted(np.flatnonzero(counts>=minimum),key=lambda j:(-int(counts[j]),int(j))) if i]
def _snap(bounds,cell,room):
    b=np.asarray(bounds,float).reshape(3,2).copy()
    b[:,0]=np.floor(b[:,0]/cell+EPS)*cell;b[:,1]=np.ceil(b[:,1]/cell-EPS)*cell
    b[:,0]=np.maximum(b[:,0],room[:,0]);b[:,1]=np.minimum(b[:,1],room[:,1])
    return None if np.any(b[:,1]-b[:,0]<cell-EPS) else np.round(b,8)
def _plane_coverage(p,b,step=.05):
    cells=np.floor(p[:,:2]/step).astype(int)
    return min(1.,len(np.unique(cells,axis=0))*step**2/max(np.prod(b[:2,1]-b[:2,0]),1e-8))
def _part(bounds,kind,role,oid,cell,room,evidence,assumed=False):
    b=_snap(bounds,cell,room)
    if b is None:return None
    return {'xb':b.ravel().tolist(),'kind':kind,'role':role,'object_id':oid,
      'rgb':[80,111,139] if kind=='chair' else [139,107,78],'opacity':1.,
      'semantic_identity_verified':False,'verified':False,
      'source':'neural_semantics_observed_surface_with_explicit_template',
      'support_is_assumed':bool(assumed),'evidence':evidence}

def _chair_table_relation(bounds,height,tables,cell):
    """Reject a putative seat/armrest level too high for its nearby table.

    No seat is lowered by a fixed amount.  A lower observed plane can compete
    separately; absent such evidence the uncertain upper patch is rejected.
    """
    nearby=[]
    for table in tables:
        b=_b(table);lo=np.maximum(bounds[:2,0],b[:2,0]);hi=np.minimum(bounds[:2,1],b[:2,1])
        gap=float(np.linalg.norm(np.maximum(0,lo-hi)))
        if gap>POLICY['nearby_table_max_xy_gap_m']:continue
        distance=float(np.linalg.norm(bounds[:2].mean(1)-b[:2].mean(1)))
        nearby.append((gap,distance,table))
    if not nearby:return True,{'nearby_table_found':False,'seat_height_not_manually_lowered':True}
    _,_,table=min(nearby,key=lambda v:(v[0],v[1],_b(v[2])[2,0],str(v[2].get('object_id',''))))
    b=_b(table);seat_top=(np.floor(height/cell+EPS)+1)*cell
    clearance=float(b[2,0]-seat_top);minimum=cell*POLICY['seat_to_table_underside_clearance_cells']
    evidence={'nearby_table_found':True,'table_object_id':table.get('object_id'),
        'table_xb':list(table['xb']),'observed_seat_plane_m':float(height),
        'snapped_seat_top_m':float(seat_top),'table_underside_m':float(b[2,0]),
        'vertical_clearance_m':clearance,'required_clearance_m':minimum,
        'seat_height_not_manually_lowered':True,'GT_or_ROI_read':False}
    return clearance>=minimum-EPS,evidence

def _chair_proposals(p,n,l,c,names,cell,room,table_surfaces=None):
    ids=[i for i,s in enumerate(names) if s in {'chair','office chair','armchair','seat','stool','folded chair','sofa chair'}]
    rejected=Counter();diagnostics=[]
    chair=np.isin(l,ids)&(c>=POLICY['semantic_confidence_min'])
    selected=np.flatnonzero(chair&(p[:,2]>=.27)&(p[:,2]<=.72)&(np.abs(n[:,2])>=.55))
    if not len(selected):return [],{'seed_points':0,'rejected':{}},[]
    bins=np.floor(p[selected,2]/.04).astype(int)
    levels,counts=np.unique(bins,return_counts=True)
    order=sorted(range(len(levels)),key=lambda i:(-int(counts[i]),int(levels[i])))
    proposals=[];tested_levels=[];instance_diagnostics=[]
    for level in order:
        z=(levels[level]+.5)*.04
        if any(abs(z-old)<.07 for old in tested_levels):continue
        tested_levels.append(z)
        chosen=selected[np.abs(p[selected,2]-z)<=.055]
        groups,split_diagnostic=split_seat_components(p[chosen,:2],step=.06,minimum=24)
        instance_diagnostics.append({'height_m':float(z),**split_diagnostic})
        for group in groups:
            idx=chosen[group];q=p[idx]
            lo,hi=np.quantile(q,[.02,.98],axis=0);width=hi[:2]-lo[:2]
            if min(width)<.25 or max(width)>1.05 or np.prod(width)>.75:
                rejected['seat_dimensions']+=1;continue
            h=float(np.median(q[:,2]));residual=float(np.quantile(abs(q[:,2]-h),.9))
            within=((p[:,:2]>=lo[:2]-.025)&(p[:,:2]<=hi[:2]+.025)).all(1)&(abs(p[:,2]-h)<=.07)
            trusted=within&(c>=.5)
            purity=float((trusted&np.isin(l,ids)).sum()/max(1,trusted.sum()))
            bounds=np.column_stack([lo,hi]);coverage=_plane_coverage(q,bounds)
            if float(c[idx].mean())<.60 or purity<.40 or coverage<.30 or residual>.055:
                rejected['seat_semantics_or_planarity']+=1;continue
            lower,relation=_chair_table_relation(bounds,h,table_surfaces or [],cell)
            if not lower:
                rejected['seat_too_high_for_nearby_table']+=1
                diagnostics.append({'kind':'chair','reason':'seat_too_high_for_nearby_table',
                    'observed_bounds':bounds.ravel().tolist(),'table_height_relation':relation})
                continue
            score=len(idx)*coverage*float(c[idx].mean())
            proposals.append({'indices':idx,'bounds':bounds,'height':h,'score':score,
              'plane_points':len(idx),'semantic_purity':purity,'coverage':coverage,
              'mean_confidence':float(c[idx].mean()),'residual_p90_m':residual,
              'table_height_relation':relation})
    kept=[]
    for proposal in sorted(proposals,key=lambda d:-d['score']):
        b=proposal['bounds'];duplicate=False
        for old in kept:
            a=old['bounds'];intersection=np.prod(np.maximum(0,_overlap(a,b)[:2]))
            if intersection/min(np.prod(a[:2,1]-a[:2,0]),np.prod(b[:2,1]-b[:2,0]))>.35:
                duplicate=True;break
        if duplicate:rejected['duplicate_seat_height_or_footprint']+=1
        else:kept.append(proposal)
    output=[]
    for prop in kept:
        h=prop['height'];b=prop['bounds'].copy();b[2]=[np.floor(h/cell+EPS)*cell,np.floor(h/cell+EPS)*cell+cell]
        b=_snap(b,cell,room)
        if b is None:continue
        oid=f'chair_fit_{len(output)+1:03d}'
        e={k:v for k,v in prop.items() if k not in {'indices','bounds','score'}}
        e.update(raw_seed_sample_rows_sha256=hashlib.sha256(np.ascontiguousarray(prop['indices']).tobytes()).hexdigest(),
                 source_family='chair',ground_truth_read=False)
        parts=[_part(b,'chair','observed_seat_template_slab',oid,cell,room,e)]
        # Match the observed seat; do not require the scanner to see all legs.
        for x in (b[0,0],b[0,1]-cell):
            for y in (b[1,0],b[1,1]-cell):
                leg=np.array([[x,x+cell],[y,y+cell],[room[2,0],b[2,0]]])
                part=_part(leg,'chair','assumed_corner_leg',oid,cell,room,{'assumption':'four corner legs under observed neural chair seat'},True)
                if part:parts.append(part)
        # Back orientation and upper extent must be supported by measured
        # same-family points above this seat; missing backs are not fabricated.
        context=chair&(p[:,2]>=b[2,1]+.08)&(p[:,2]<=min(1.45,b[2,1]+.85))
        context&=((p[:,:2]>=b[:2,0]-.12)&(p[:,:2]<=b[:2,1]+.12)).all(1)
        best=None
        for axis in (0,1):
            cand=np.flatnonzero(context&(abs(n[:,axis])>=.65))
            if len(cand)<18:continue
            u,count=np.unique(np.floor(p[cand,axis]/.05).astype(int),return_counts=True)
            center=(u[np.argmax(count)]+.5)*.05
            sub=cand[abs(p[cand,axis]-center)<=.07]
            if len(sub)<18:continue
            back=p[sub];a,d=np.quantile(back,[.02,.98],axis=0);other=1-axis
            if d[2]-a[2]<.15 or d[other]-a[other]<.20:continue
            side=0 if center<np.mean(b[axis]) else 1
            if abs(center-b[axis,side])>.20:continue
            quality=len(sub)*float(c[sub].mean())
            if best is None or quality>best[0]:best=(quality,axis,side,a,d,len(sub),center)
        if best:
            _,axis,side,a,d,count,center=best;back=b.copy();other=1-axis
            back[axis]=[b[axis,0],b[axis,0]+cell] if side==0 else [b[axis,1]-cell,b[axis,1]]
            back[other]=[max(b[other,0],a[other]),min(b[other,1],d[other])]
            back[2]=[b[2,1],max(b[2,1]+cell,d[2])]
            part=_part(back,'chair','observed_back_direction_template_slab',oid,cell,room,
                {'semantic_back_points':count,'observed_plane_coordinate_m':float(center),
                 'attached_to_seat_edge_is_grid_template_approximation':True})
            if part:parts.append(part)
        output.append({'object_id':oid,'kind':'chair','semantic_family':'chair','verified':False,
          'mean_neural_confidence':prop['mean_confidence'],'evidence':e,
          'assumed_corner_legs':4,'backrest_observed':bool(best),'parts':parts})
    return output,{'seed_points':len(selected),'height_levels_tested':len(tested_levels),
      'raw_plane_proposals':len(proposals),'deduplicated_seats':len(output),'rejected':dict(rejected),
      'instance_separation':instance_diagnostics},diagnostics

def _storage_proposals(p,n,l,c,names,cell,room):
    ids=[i for i,s in enumerate(names) if s in {'bookcase','bookshelf','cabinet','shelf','wardrobe','file cabinet','closet','kitchen cabinet'}]
    chosen=np.flatnonzero(np.isin(l,ids)&(c>=.55));rejected=Counter();output=[]
    for group in _components(p[chosen],.12,minimum=60):
        idx=chosen[group];q=p[idx];lo,hi=np.quantile(q,[.02,.98],axis=0);extent=hi-lo
        # Missing/zero normals carry no evidence for a vertical cabinet face.
        vertical=float(((abs(n[idx,2])<=.50)&(np.linalg.norm(n[idx],axis=1)>.5)).mean())
        if c[idx].mean()<.60 or vertical<.35:
            rejected['storage_neural_or_vertical_support']+=1;continue
        if lo[2]>.85 or hi[2]-lo[2]<.60 or hi[2]>room[2,1]+.15 or min(extent[:2])<.20 or max(extent[:2])>3.5 or np.prod(extent[:2])>6.:
            rejected['storage_floating_fragment_or_dimensions']+=1;continue
        observed_lo=float(lo[2]);lo[2]=room[2,0]
        oid=f'cabinet_fit_{len(output)+1:03d}'
        e={'semantic_points':len(idx),'observed_bounds':np.column_stack(np.quantile(q,[.02,.98],axis=0)).ravel().tolist(),
          'observed_bottom_m':observed_lo,'vertical_normal_fraction':vertical,
          'ground_extension_is_assumption':observed_lo>cell,'solid_envelope_is_assumption':True,
          'ground_truth_read':False,'source_class_names':sorted({names[int(v)] for v in l[idx]})}
        part=_part(np.column_stack([lo,hi]),'cabinet','semantic_bookcase_envelope',oid,cell,room,e,True)
        if part:output.append({'object_id':oid,'kind':'cabinet','semantic_family':'bookcase_or_storage',
          'verified':False,'mean_neural_confidence':float(c[idx].mean()),'evidence':e,'parts':[part]})
    return output,{'semantic_seed_points':len(chosen),'proposals':len(output),'rejected':dict(rejected)}

def augment(result,prediction_dir,out=None,preserve_existing_chairs=False):
    """Preserve observed structure/tabletops; assumed supports may yield locally."""
    started=time.perf_counter();result=copy.deepcopy(result);g=result['geometry']
    prediction_dir=Path(prediction_dir)
    report=json.loads((prediction_dir/'report.json').read_text(encoding='utf-8-sig'))
    if report['input_sha256']!=result['input_sha256']:raise ValueError('Furniture source differs from room')
    with np.load(prediction_dir/'pred.npz',allow_pickle=False) as d:
        xyz=d['xyz'];normal=d['normal'];label=d['label'];confidence=d['confidence'];names=list(map(str,d['class_names']))
    rotation=np.asarray(g['transform']['rotation_world_to_aligned']);origin=np.asarray(g['transform']['origin_aligned'])
    p=xyz@rotation-origin;n=_unit_normals(normal@rotation)
    room=np.asarray(g['transform']['crop_bounds']).reshape(3,2);cell=float(g['cell'])
    valid=(np.isfinite(p).all(1)&np.isfinite(n).all(1)&np.isfinite(confidence)
           &(p>=room[:,0]).all(1)&(p<=room[:,1]).all(1))
    index=np.flatnonzero(valid);index=index[_sample(p[index],.03)]
    p,n,l,c=p[index],n[index],label[index],confidence[index]
    original_boxes=copy.deepcopy(g['boxes']);original_objects=copy.deepcopy(g.get('template_objects',[]))
    # Refit chairs under one uniform seat policy; preserve all other geometry.
    removed_chair_ids={o['object_id'] for o in original_objects if o.get('kind')=='chair'} if not preserve_existing_chairs else set()
    deferred_support_indices={i for i,b in enumerate(original_boxes)
        if b.get('kind') in {'support','table'} and b.get('support_is_assumed') is True
        and b.get('role') in {'assumed_corner_leg','assumed_central_support'}}
    retained_indices=[i for i,b in enumerate(original_boxes)
        if (preserve_existing_chairs or b.get('kind')!='chair') and i not in deferred_support_indices]
    old_to_new={old:new for new,old in enumerate(retained_indices)}
    boxes=[original_boxes[i] for i in retained_indices]
    objects=[o for o in original_objects if preserve_existing_chairs or o.get('kind')!='chair']
    for obj in objects:
        # A station can own a source tabletop whose box object_id still names
        # table_001 while the grouping object is unit_001. Preserve explicit
        # ownership indices rather than guessing ownership from name strings.
        if any(i in deferred_support_indices for i in obj['box_indices']):
            obj['support_is_assumed']=True
            obj['support_layout_pending']=True
        obj['box_indices']=[old_to_new[i] for i in obj['box_indices'] if i in old_to_new]
        obj['parts']=len(obj['box_indices']);obj['selected_parts']=[copy.deepcopy(boxes[i]) for i in obj['box_indices']]
    table_surfaces=[v for v in g['boxes'] if v.get('role')=='observed_tabletop'
        and v.get('kind') in {'platform','table'} and not v.get('support_is_assumed',False)]
    chair,chair_metrics,diagnostics=_chair_proposals(p,n,l,c,names,cell,room,table_surfaces)
    storage,storage_metrics=_storage_proposals(p,n,l,c,names,cell,room)
    rejected=Counter();accepted=[];collision_audits=[];assumed_edits=0
    chair_names={'chair','office chair','armchair','seat','stool','folded chair','sofa chair'}
    chair_ids=[i for i,name in enumerate(names) if name in chair_names]
    chair_points=p[np.isin(l,chair_ids)&(c>=POLICY['semantic_confidence_min'])]
    for obj in chair+storage:
        parts=[v for v in obj.pop('parts') if v]
        if preserve_existing_chairs:
            obj['object_id']='aux_'+obj['object_id']
            for part in parts:part['object_id']=obj['object_id']
        # Storage proposals overlapping an existing semantic storage object
        # are duplicates, not a reason to create a second envelope.
        if obj['kind']=='cabinet':
            b=_b(parts[0]);duplicate=False
            for old in objects:
                if old['kind']!='cabinet':continue
                oldparts=[boxes[i] for i in old['box_indices']]
                if not oldparts:continue
                a=np.column_stack([np.min([_b(v)[:,0] for v in oldparts],axis=0),np.max([_b(v)[:,1] for v in oldparts],axis=0)])
                intersection=np.prod(np.maximum(0,_overlap(a,b)))
                if intersection/min(_vol(a),_vol(b))>.30:duplicate=True;break
            if duplicate:rejected['duplicate_existing_storage']+=1;continue
        collision=False
        if obj['kind']=='chair':
            resolved=resolve_chair(parts,boxes,cell,chair_points=chair_points)
            collision_audits.append({'object_id':obj['object_id'],**resolved['audit']})
            collision=not resolved['accepted']
            if not collision:
                edits=resolved['frozen_replacements'];parts=resolved['parts']
                if edits:
                    boxes,mapping=apply_frozen_replacements(boxes,edits)
                    assumed_edits+=len(edits)
                    for old in objects:
                        before_indices=old['box_indices']
                        old['box_indices']=[j for i in before_indices for j in mapping[i]]
                        old['parts']=len(old['box_indices'])
                        old['selected_parts']=[copy.deepcopy(boxes[i]) for i in old['box_indices']]
                        if any(i in edits for i in before_indices):
                            old['assumed_support_may_be_incomplete']=True
                            old['support_template_locally_trimmed_for_observed_chair']=True
                obj['collision_resolution']=resolved['audit']
                obj['backrest_exported']=any(v.get('role')=='observed_back_direction_template_slab' for v in parts)
                obj['assumed_corner_legs_requested']=obj.get('assumed_corner_legs',4)
                leg_sources={tuple(v.get('conflict_resolution',{}).get('source_xb',v['xb']))
                             for v in parts if v.get('role')=='assumed_corner_leg'}
                obj['assumed_corner_legs']=len(leg_sources)
                obj['assumed_support_may_be_incomplete']=any(
                    a['action']=='clip_or_omit_assumed_chair_leg' for a in resolved['audit']['actions'])
        else:
            for part in parts:
                b=_b(part)
                if any(np.all(_overlap(b,_b(old))>EPS) for old in boxes):collision=True;break
        if collision:
            rejected[obj['kind']+':collision_with_frozen_preferred_geometry']+=1
            diagnostics.append({'object_id':obj['object_id'],'kind':obj['kind'],'reason':'collision_with_frozen_geometry','proposal':obj,'parts':parts})
            continue
        if any(np.all(_overlap(_b(a),_b(b))>EPS) for i,a in enumerate(parts) for b in parts[:i]):
            raise AssertionError('Furniture template overlaps itself')
        obj.update(parts=len(parts),box_indices=list(range(len(boxes),len(boxes)+len(parts))),
          selected_parts=copy.deepcopy(parts),formal_export=True,semantic_identity_verified=False,
          recognition_source='fixed_neural_seat_or_storage_fitter',engineering_template=True)
        boxes.extend(parts);objects.append(obj);accepted.append(obj)
    frozen_before=[v for v in original_boxes if (preserve_existing_chairs or v.get('kind')!='chair')
        and not (v.get('role') in {'assumed_corner_leg','assumed_central_support'} and v.get('support_is_assumed') is True
                 and v.get('kind') in {'support','table'})]
    if not all(any(v==b for b in boxes) for v in frozen_before):
        raise AssertionError('Observed frozen room, columns or table surfaces changed')
    g['boxes']=boxes;g['template_objects']=objects
    # Use the same aligned, uniformly sampled observations as furniture fitting.
    # Labels are predictions, never author annotations. A new assumed post
    # must respect measured occupancy even where no chair template was fitted.
    g,support_layout=reconcile_table_supports(g,evidence={
        'p':p,'n':n,'label':l,'confidence':c,'names':names})
    boxes=g['boxes'];objects=g['template_objects']
    g.setdefault('diagnostic_objects',[]).extend(diagnostics)
    metric={'policy':POLICY,'source_prediction_sha256':_sha(prediction_dir/'pred.npz'),
      'chair_fitting':chair_metrics,'storage_fitting':storage_metrics,
      'removed_prior_chair_objects':sorted(removed_chair_ids),'accepted_by_kind':dict(Counter(o['kind'] for o in accepted)),
      'accepted_new_objects':len(accepted),'rejected':dict(rejected),
      'object_counts_after':dict(Counter(o['kind'] for o in objects)),
      'shell_columns_desk_coordinates_unchanged':not bool(deferred_support_indices or assumed_edits),
      'observed_shell_columns_tabletops_unchanged':True,'assumed_table_legs_locally_edited':assumed_edits,
      'deferred_assumed_table_support_part_count':len(deferred_support_indices),
      'deferred_assumed_table_supports':[copy.deepcopy(original_boxes[i]) for i in sorted(deferred_support_indices)],
      'chair_collision_resolution':collision_audits,'ground_truth_or_review_read':False,
      'continuous_table_support_layout':support_layout,
      'network_weights_changed':False,'preserve_existing_chairs':preserve_existing_chairs,
      'prediction_checkpoint_sha256':report.get('checkpoint_sha256'),
      'source_vocabulary':names,'cross_head_softmax_compared':False,
      'elapsed_s':time.perf_counter()-started}
    g.setdefault('metrics',{})['auxiliary_furniture' if preserve_existing_chairs else 'furniture']=metric
    g.setdefault('assumptions',[]).extend([
      'Chairs require predicted chair semantics and an observed seat plane; four ground-reaching corner legs are explicit engineering templates, not observed geometry or neural completion.',
      'Chair back slabs are emitted only with same-family measured vertical points; attachment to the seat edge is grid simplification.',
      'Bookcase/storage envelopes fill measured semantic extents; up to 0.85m missing lower scan may be extended to floor as a declared assumption.',
      'Observed room, building columns and table surfaces remain unchanged. An upper horizontal chair-like patch too high for its nearby tabletop is rejected rather than pushed down without evidence.',
      'Assumed table legs are globally rebuilt as whole floor-to-tabletop posts outside conservative chair bodies and checked against aligned, uniformly sampled source observations. Trusted chair points veto placement; unknown occupied locations remain unresolved. Small-table central locations with measured vertical support evidence may be preferred; otherwise four inset posts or a central fallback require a free location. Missing support is declared rather than filled through observed objects. No disconnected table-leg fragments are retained; template shape and unobserved continuation remain engineering approximations, not neural completion or statics validation.'])
    result['geometry']=g
    result['furniture_metrics']=metric;result['schema']='room_with_neural_seat_storage_templates_v1'
    result['after_regularization_counts']=dict(Counter(b['kind'] for b in boxes))
    if out is not None:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        (out/'geometry.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('geometry',type=Path);parser.add_argument('--pred',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();result=json.loads(args.geometry.read_text(encoding='utf-8-sig'))
    value=augment(result,args.pred,args.out)
    print(json.dumps(value['furniture_metrics'],ensure_ascii=False))
if __name__=='__main__':main()
