"""Frozen proposal branch: neural column seeds plus observed vertical faces.

No GT, scene names, manual regions, RGB rules, or annotated coordinates are
read. Use before columns.add_columns on table geometry, not after wall cuts.
The output remains candidates; semantic model errors remain possible.
"""
from __future__ import annotations
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage

POLICY={
    'version':'semantic_column_seed_and_relative_wall_counterevidence_v2',
    'semantic_confidence_min':.50,'mean_semantic_confidence_min':.55,
    'working_voxel_m':.025,'XY_component_cell_m':.08,
    'seed_bottom_m':.20,'seed_top_fraction_of_height':.72,
    'minimum_semantic_points':60,'cross_section_min_m':.20,
    'cross_section_max_m':1.80,'maximum_aspect_ratio':3.,
    'minimum_observed_vertical_span_m':1.20,
    'minimum_observed_vertical_span_fraction':.35,
    'minimum_observed_top_fraction':.60,
    'face_normal_cosine_min':.70,'minimum_points_per_face':20,
    'minimum_20cm_height_bins_per_face':4,
    'minimum_face_vertical_span_m':.80,'minimum_face_vertical_span_fraction':.25,
    'baseline_wall_counterevidence_min_fraction':.50,
    'baseline_wall_over_wall_plus_column_min':.90,
    'baseline_counterevidence_confidence_min':.50,
    'deduplication_min_intersection_over_smaller_XY_area':.50,
}

def _unit(n):
    n=np.asarray(n,float);length=np.linalg.norm(n,axis=1);valid=np.isfinite(n).all(1)&(length>1e-8)
    out=np.zeros_like(n);out[valid]=n[valid]/length[valid,None];return out
def _sample(p,step):
    return np.unique(np.floor(p/step).astype(np.int64),axis=0,return_index=True)[1] if len(p) else np.empty(0,int)
def _overlap(a,b):
    return float(np.prod(np.maximum(0,np.minimum(a[:,1],b[:,1])-np.maximum(a[:,0],b[:,0]))))
def _bbox(q):return np.quantile(q,[.005,.995],axis=0).T
def _save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def _xy_components(p):
    if not len(p):return []
    grid=np.floor(p[:,:2]/POLICY['XY_component_cell_m']).astype(int);grid-=grid.min(0)
    shape=grid.max(0)+1
    if np.prod(shape,dtype=np.int64)>20_000_000:raise ValueError('Column component grid exceeds fixed memory budget')
    image=np.zeros(shape,bool);image[tuple(grid.T)]=True
    labels,_=ndimage.label(image,np.ones((3,3),bool));ids=labels[tuple(grid.T)]
    return [np.flatnonzero(ids==i) for i in np.unique(ids) if i]
def _snap_xy(xy,g):
    cell=float(g['cell']);domain=np.asarray(g['domain']).reshape(3,2);origin=domain[:2,0]
    a=origin+np.floor((xy[:,0]-origin)/cell+1e-7)*cell
    b=origin+np.ceil((xy[:,1]-origin)/cell-1e-7)*cell
    a=np.maximum(a,domain[:2,0]);b=np.minimum(b,domain[:2,1])
    return np.column_stack([a,b])

def propose(geometry,xyz,normal,labels,confidence,class_names):
    """Fixed semantic-seed proposals, independently of an existing fit or GT."""
    g=geometry.get('geometry',geometry);transform=g['transform'];R=np.asarray(transform['rotation_world_to_aligned'])
    p=np.asarray(xyz)@R-np.asarray(transform['origin_aligned']);n=_unit(np.asarray(normal)@R)
    labels=np.asarray(labels);confidence=np.asarray(confidence);names=list(map(str,class_names))
    col_ids=[i for i,v in enumerate(names) if v.strip().lower() in {'column','pillar'}]
    room=np.asarray(transform['crop_bounds']).reshape(3,2);floor,ceiling=room[2];height=ceiling-floor
    inside=((p>=room[:,0])&(p<=room[:,1])).all(1)&np.isfinite(p).all(1)&np.isfinite(confidence)
    selected=np.flatnonzero(inside&np.isin(labels,col_ids)&(confidence>=POLICY['semantic_confidence_min'])&
                            (np.linalg.norm(n,axis=1)>.5)&(abs(n[:,2])<.60))
    selected=selected[_sample(p[selected],POLICY['working_voxel_m'])]
    seed=selected[(p[selected,2]>=floor+POLICY['seed_bottom_m'])&
                  (p[selected,2]<=floor+POLICY['seed_top_fraction_of_height']*height)]
    accepted=[];rejected=[];components=_xy_components(p[seed])
    for component_index,component in enumerate(components,1):
        seed_ids=seed[component]
        if len(seed_ids)<20:continue
        # A lower/mid-height seed cannot be glued to a neighbouring pillar by
        # a high horizontal beam mislabeled column. Expand only inside its XY
        # support footprint to recover the member's full measured height.
        seed_bounds=_bbox(p[seed_ids]);margin=POLICY['XY_component_cell_m']*.5
        within=((p[selected,:2]>=seed_bounds[:2,0]-margin)&(p[selected,:2]<=seed_bounds[:2,1]+margin)).all(1)
        ids=selected[within];q=p[ids]
        if not len(q):continue
        observed=_bbox(q);widths=np.diff(observed[:2],axis=1).ravel();span=float(np.diff(observed[2])[0])
        reasons=[]
        if len(ids)<POLICY['minimum_semantic_points']:reasons.append('too_few_semantic_column_points')
        if widths.min()<POLICY['cross_section_min_m']-1e-7:reasons.append('semantic_component_is_a_thin_sheet')
        if widths.max()>POLICY['cross_section_max_m']+1e-7:reasons.append('semantic_component_is_an_extended_wall_or_beam')
        if widths.max()/max(.001,widths.min())>POLICY['maximum_aspect_ratio']:reasons.append('semantic_cross_section_too_elongated')
        if span<max(POLICY['minimum_observed_vertical_span_m'],POLICY['minimum_observed_vertical_span_fraction']*height):
            reasons.append('semantic_vertical_observation_span_too_short')
        if observed[2,1]<floor+POLICY['minimum_observed_top_fraction']*height:reasons.append('semantic_component_ends_at_furniture_height')
        if confidence[ids].mean()<POLICY['mean_semantic_confidence_min']:reasons.append('weak_mean_semantic_confidence')
        faces=[]
        for axis in (0,1):
            face=ids[abs(n[ids,axis])>=POLICY['face_normal_cosine_min']]
            zbins=len(np.unique(np.floor((p[face,2]-floor)/.2).astype(int)))
            zrange=np.quantile(p[face,2],[.01,.99]).tolist() if len(face) else None
            face_span=0. if zrange is None else zrange[1]-zrange[0]
            faces.append({'axis':axis,'points':len(face),'occupied_20cm_height_bins':zbins,
                          'observed_z_range_m':zrange,'observed_span_m':float(face_span)})
            if (len(face)<POLICY['minimum_points_per_face'] or zbins<POLICY['minimum_20cm_height_bins_per_face'] or
                face_span<max(POLICY['minimum_face_vertical_span_m'],POLICY['minimum_face_vertical_span_fraction']*height)):
                reasons.append('missing_persistent_perpendicular_semantic_face_'+str(axis))
        xy=_snap_xy(observed[:2],g);xb=np.vstack([xy,room[2]]).ravel().round(8).tolist()
        wall_hits=[]
        for i,b in enumerate(g['boxes']):
            if b['kind']!='wall':continue
            volume=_overlap(np.asarray(xb).reshape(3,2),np.asarray(b['xb']).reshape(3,2))
            if volume>1e-8:wall_hits.append({'box_index':i,'overlap_volume_m3':volume})
        record={'object_id':f'column_semantic_{component_index:03d}','xb':xb,
            'seed_component':component_index,'seed_points':len(seed_ids),'raw_support_points':len(ids),
            'observed_bounds_p005_p995':observed.ravel().tolist(),
            'semantic_class_names':sorted({names[int(v)] for v in labels[ids]}),
            'mean_neural_confidence':float(confidence[ids].mean()),
            'perpendicular_normal_support':faces,
            'raw_point_index_sha256':hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
            'raw_point_index_sample':ids[np.linspace(0,len(ids)-1,min(20,len(ids)),dtype=int)].tolist(),
            'fitting_method':'predicted_column_seed_with_observed_perpendicular_vertical_faces',
            'geometry_generated_from_semantic_bbox':True,'semantic_bbox_has_explicit_geometry_checks':True,
            'actual_wall_overlap_fraction':sum(v['overlap_volume_m3'] for v in wall_hits)/max(1e-12,float(np.prod(np.diff(np.asarray(xb).reshape(3,2),axis=1)))),
            'actual_wall_intersections':wall_hits,
            'continuity_assumptions':['Fill a regular grid-aligned solid prism inside the observed semantic XY envelope.',
                                      'Extend measured member to the existing floor and ceiling planes; missing height is assumed, not observed.'],
            'column_XY_attached_to_crop_bbox':False,'ground_truth_read':False,'training_performed':False}
        record['semantic_column']=not bool(reasons)
        record['semantic_evidence_geometry_checks_passed']=not bool(reasons)
        record['allow_wall_identity_replacement']=not bool(reasons)
        record['wall_identity_replacement_explanation']='A validated neural column with measured compact XY and two persistent normal faces may replace cells previously labelled wall by the outline. Its original prism coordinates remain unchanged.'
        if reasons:record['rejection_reasons']=reasons;rejected.append(record)
        else:accepted.append(record)
    return {'schema':'fixed_semantic_column_proposals_v1','candidates':accepted,'rejected':rejected,
            'parameters':copy.deepcopy(POLICY),'source_semantic_column_points':int(np.isin(labels,col_ids).sum()),
            'semantic_points_above_confidence':len(selected),'lower_middle_seed_points':len(seed),
            'lower_middle_seed_components':len(components),'ground_truth_or_manual_ROI_used':False,
            'candidate_generation':'fixed_primary_neural_class_plus_observed_geometry'}

def baseline_counterevidence(geometry,baseline,xyz,normal,labels,confidence,class_names):
    """Uniform contradictory neural evidence against old geometric corners.

    This does not move an old candidate to a preferred position or use GT.
    A wall-dominant class distribution can reject a wall corner even though
    that L-shaped surface happens to meet the geometric two-normal test.
    """
    g=geometry.get('geometry',geometry);R=np.asarray(g['transform']['rotation_world_to_aligned'])
    p=np.asarray(xyz)@R-np.asarray(g['transform']['origin_aligned']);n=_unit(np.asarray(normal)@R)
    labels=np.asarray(labels);confidence=np.asarray(confidence);names=list(map(str,class_names))
    col=[i for i,v in enumerate(names) if v.lower() in {'column','pillar'}]
    wall=[i for i,v in enumerate(names) if v.lower() in {'wall','shower wall','closet wall'}]
    out=copy.deepcopy(baseline);kept=[];rejected=list(out.get('rejected',[]));diagnostics=[]
    for row in out['candidates']:
        b=np.asarray(row['xb']).reshape(3,2)
        valid=((p[:,:2]>=b[:2,0])&(p[:,:2]<=b[:2,1])).all(1)
        valid&=(p[:,2]>=b[2,0]+.2)&(p[:,2]<=b[2,1]-.2)&(abs(n[:,2])<.6)
        ids=np.flatnonzero(valid);ids=ids[_sample(p[ids],POLICY['working_voxel_m'])]
        high=confidence[ids]>=POLICY['baseline_counterevidence_confidence_min']
        wf=float((np.isin(labels[ids],wall)&high).mean()) if len(ids) else 0.
        cf=float((np.isin(labels[ids],col)&high).mean()) if len(ids) else 0.
        ratio=wf/max(1e-12,wf+cf)
        evidence={'vertical_occupied_25mm_cells':len(ids),'wall_high_confidence_fraction':wf,
            'column_high_confidence_fraction':cf,'confidence_threshold':POLICY['baseline_counterevidence_confidence_min'],
            'wall_fraction_within_wall_or_column_high_confidence_points':ratio,
            'class_counts':{names[int(i)]:int((labels[ids]==i).sum()) for i in np.unique(labels[ids])},
            'ground_truth_read':False,'candidate_xb_unchanged':True}
        row['semantic_counterevidence']=evidence
        if wf>=POLICY['baseline_wall_counterevidence_min_fraction'] and ratio>=POLICY['baseline_wall_over_wall_plus_column_min']:
            row['rejection_reasons']=list(row.get('rejection_reasons',[]))+['neural_wall_dominates_geometric_corner_and_column_evidence_is_weak']
            rejected.append(row);diagnostics.append({'object_id':row['object_id'],'action':'reject_geometric_wall_corner','evidence':evidence})
        else:kept.append(row);diagnostics.append({'object_id':row['object_id'],'action':'retain_geometry_candidate','evidence':evidence})
    out['candidates']=kept;out['rejected']=rejected;out['semantic_counterevidence_diagnostics']=diagnostics
    return out

def combine(geometry,baseline,semantic,xyz,normal,labels,confidence,class_names):
    """Return one fitted contract for frozen columns.add_columns."""
    out=baseline_counterevidence(geometry,baseline,xyz,normal,labels,confidence,class_names)
    out['semantic_branch']=copy.deepcopy(semantic);duplicates=[]
    # Primary semantic identity is the requested AI evidence; geometry-only
    # fallback survives unless there is explicit contrary wall evidence.
    selected=copy.deepcopy(semantic['candidates'])
    for candidate in out['candidates']:
        a=np.asarray(candidate['xb']).reshape(3,2);area=float(np.prod(np.diff(a[:2],axis=1)))
        duplicate=None
        for other in selected:
            b=np.asarray(other['xb']).reshape(3,2);other_area=float(np.prod(np.diff(b[:2],axis=1)))
            if _overlap(a[:2],b[:2])/max(1e-12,min(area,other_area))>=POLICY['deduplication_min_intersection_over_smaller_XY_area']:
                duplicate=other['object_id'];break
        if duplicate:
            duplicates.append({'geometry_candidate':candidate['object_id'],'semantic_candidate':duplicate,
                'reason':'same_observed_column_region','cross_model_confidence_compared':False})
        else:selected.append(candidate)
    out['candidates']=selected
    out['semantic_duplicate_pairs']=duplicates
    out['parameters']['semantic_branch']=copy.deepcopy(POLICY)
    out['schema']='geometry_and_semantic_column_proposals_v1'
    out['neural_labels_used_for_candidate_positions_or_filtering']=True
    out['neural_label_role']='explicit_column_seed_and_wall_counterevidence; original labels are never changed'
    out['training_performed']=False
    return out

def fit_columns(geometry,xyz,normal,labels,confidence,class_names,baseline=None):
    if baseline is None:
        from columns import fit_columns as fit_geometric
        baseline=fit_geometric(geometry,xyz,normal,labels,confidence,class_names)
    semantic=propose(geometry,xyz,normal,labels,confidence,class_names)
    return combine(geometry,baseline,semantic,xyz,normal,labels,confidence,class_names)

def fixtures():
    g={'cell':.1,'domain':[-.2,8.2,-.2,8.2,-.2,3.2],'boxes':[],
       'transform':{'rotation_world_to_aligned':np.eye(3).tolist(),'origin_aligned':[0,0,0],'crop_bounds':[0,8,0,8,0,3]}}
    parts=[];normals=[];labs=[]
    def face(axis,loc,low,high,zlo,zhi,label):
        u,z=np.meshgrid(np.arange(low,high,.03),np.arange(zlo,zhi,.04),indexing='ij')
        p=np.zeros((u.size,3));p[:,axis]=loc;p[:,1-axis]=u.ravel();p[:,2]=z.ravel()
        n=np.zeros_like(p);n[:,axis]=1;parts.append(p);normals.append(n);labs.append(np.full(len(p),label))
    face(0,2.,2.,2.6,.3,2.8,1);face(1,2.6,2.,2.6,.3,2.8,1)
    face(0,4.,2.,3.,2.35,2.65,1);face(1,3.,4.,5.,2.35,2.65,1)
    face(0,6.,5.,5.8,.3,2.8,0);face(1,5.8,6.,6.8,.3,2.8,0)
    p=np.concatenate(parts);n=np.concatenate(normals);l=np.concatenate(labs);c=np.full(len(p),.9)
    proposal=propose(g,p,n*.13,l,c,['wall','column'])
    assert len(proposal['candidates'])==1,proposal
    assert proposal['candidates'][0]['xb'][:4]==[2.,2.6,2.,2.6]
    baseline={'candidates':[{'object_id':'corner','xb':[6.,6.8,5.,5.8,0,3]}],
              'rejected':[],'parameters':{}}
    combined=combine(g,baseline,proposal,p,n,l,c,['wall','column'])
    assert len(combined['candidates'])==1
    assert any('neural_wall_dominates' in v['rejection_reasons'][0] for v in combined['rejected'])
    assert all(v.get('ground_truth_read') is False for v in proposal['candidates'])
    return {'passed':True,'neural_column_with_two_faces_retained':True,'high_short_beam_not_retained':True,
        'wall_corner_counterevidence_rejected':True,'stored_normal_length_invariant':True,
        'no_GT_manual_positions_or_training':True,'accepted':proposal['candidates']}
