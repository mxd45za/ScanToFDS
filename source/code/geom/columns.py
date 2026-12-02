"""Point-supported structural column recovery on a regular FDS grid.

This module does not train a neural network. It fits geometry-first candidates
from vertically persistent raw observations. Existing neural labels are reported
for diagnostics and do not seed or filter column positions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from collections import Counter
import hashlib
import copy
import time
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
WALL_COMPATIBILITY = {
    'version': 'piecewise_wall_column_union_v1',
    'wall_dominated_fraction_min': .50,
    'wall_dominated_interpretation': 'At least half the proposed column volume is already represented by the actual wall solids.',
    'attached_column_policy': 'Preserve the accepted original regular column prism and subtract only its intersecting cells from wall cuboids.',
    'column_coordinates_moved': False,
}


def local_data(geometry, xyz, normal):
    geo = geometry.get('geometry', geometry)
    transform = geo['transform']
    rotation = np.asarray(transform['rotation_world_to_aligned'])
    origin = np.asarray(transform['origin_aligned'])
    n = np.asarray(normal, dtype=float) @ rotation
    length = np.linalg.norm(n, axis=1)
    good = np.isfinite(n).all(1) & np.isfinite(length) & (length > 1e-8)
    n[good] /= length[good, None]
    n[~good] = 0.
    return np.asarray(xyz) @ rotation - origin, n


def _persistence(geometry,p,n):
    geo=geometry.get('geometry',geometry)
    bounds=np.asarray(geo['transform']['crop_bounds']).reshape(3,2)
    step=.1
    valid=np.all((p>=bounds[:,0])&(p<=bounds[:,1]),axis=1)
    valid_normal = np.isfinite(n).all(1) & (np.linalg.norm(n, axis=1) > 1e-8)
    m=valid&valid_normal&(p[:,2]>bounds[2,0]+.3)&(p[:,2]<bounds[2,1]-.5)&(abs(n[:,2])<.6)
    shape=tuple(np.ceil(np.diff(bounds,axis=1).ravel()/step).astype(int)+1)
    grid=np.floor((p[m]-bounds[:,0])/step+1e-9).astype(int)
    count=np.zeros(shape,np.int32);np.add.at(count,tuple(grid.T),1)
    return (count>=3),bounds


def explore_components(geometry,p,n):
    occ,bounds=_persistence(geometry,p,n)
    score=occ.sum(2)
    outputs=[]
    xx,yy=np.indices(score.shape)*.1+bounds[:2,0,None,None]+.05
    # Discard only the planar room boundary band before finding protrusions.
    interior=(xx>bounds[0,0]+.2)&(xx<bounds[0,1]-.2)&(yy>bounds[1,0]+.2)&(yy<bounds[1,1]-.2)
    for threshold in [22,27,32,37]:
        mask=(score>=threshold)&interior
        mask=ndimage.binary_closing(mask,structure=np.ones((3,3)))
        cc,num=ndimage.label(mask,structure=np.ones((3,3)))
        comps=[]
        for k in range(1,num+1):
            ij=np.argwhere(cc==k)
            if len(ij)<2:continue
            box=np.stack((ij.min(0)*.1+bounds[:2,0],(ij.max(0)+1)*.1+bounds[:2,0]),1)
            comps.append({'xyb':box.ravel().round(3).tolist(),'cells':len(ij),'max':int(score[cc==k].max()),'median':float(np.median(score[cc==k]))})
        outputs.append({'threshold':threshold,'components':comps})
    return outputs


def fit_columns(geometry, xyz, normal, labels, confidence, class_names):
    """Fit compact vertical room members from repeated raw XYZ observations.

    Coordinates are computed from the input's existing room transform. No
    scene-specific ROI, object position, RGB rule or learned completion is used.
    The prism interior, unobserved reverse faces and floor/ceiling extension are
    explicit structural continuity assumptions, not measured solid material.
    """
    geo=geometry.get('geometry',geometry)
    cell=float(geo['cell'])
    # Detection uses a fixed physical 10 cm evidence grid independently of
    # FDS resolution; final coordinates snap to the requested FDS grid.
    p,n=local_data(geometry,xyz,normal)
    occ,room=_persistence(geometry,p,n)
    detection_cell=.1
    score=occ.sum(2)
    xx,yy=np.indices(score.shape)*detection_cell+room[:2,0,None,None]+detection_cell/2
    height=float(room[2,1]-room[2,0])
    min_occupied_m=max(1.2,.48*(height-.8))
    threshold=int(np.ceil(min_occupied_m/detection_cell))
    interior=(xx>room[0,0]+.2)&(xx<room[0,1]-.2)&(yy>room[1,0]+.2)&(yy<room[1,1]-.2)
    # Hysteresis keeps a strong multi-height core and its slightly more
    # occluded continuous surfaces. A strict threshold alone truncated the
    # far half of a real wall-attached member.
    weak_threshold=int(np.ceil(.8*threshold))
    strong=(score>=threshold)&interior
    mask=(score>=weak_threshold)&interior
    mask=ndimage.binary_closing(mask,structure=np.ones((3,3)))
    cc,num=ndimage.label(mask,structure=np.ones((3,3)))
    grid=np.floor((p-room[:,0])/detection_cell+1e-9).astype(int)
    valid=np.all((p>=room[:,0])&(p<=room[:,1]),axis=1)
    in_grid=valid&(grid[:,0]>=0)&(grid[:,0]<score.shape[0])&(grid[:,1]>=0)&(grid[:,1]<score.shape[1])
    safe=np.clip(grid[:,:2],0,np.array(score.shape)-1)
    point_cc=cc[tuple(safe.T)]
    column_id=list(class_names).index('column') if 'column' in class_names else -1
    candidates=[];rejected=[]
    for k in range(1,num+1):
        ij=np.argwhere(cc==k)
        if not len(ij):continue
        if not np.any(strong[cc==k]):continue
        xy=np.stack((ij.min(0)*detection_cell+room[:2,0],(ij.max(0)+1)*detection_cell+room[:2,0]),axis=1)
        widths=np.diff(xy,axis=1).ravel()
        reasons=[]
        if len(ij)<5:reasons.append('too_few_persistent_XY_cells')
        if widths.min()<.25-1e-7:reasons.append('thin_vertical_sheet_not_compact_column')
        if widths.max()>1.8+1e-7:reasons.append('extended_wall_or_partition_not_compact_column')
        if widths.max()/max(widths.min(),.01)>4.1:reasons.append('elongated_cross_section')
        ids=np.flatnonzero(in_grid&(point_cc==k)&(p[:,2]>room[2,0]+.3)&(p[:,2]<room[2,1]-.5)&(abs(n[:,2])<.6))
        q=p[ids]
        if len(q)<100:reasons.append('too_few_raw_vertical_points')
        raw_bounds=np.quantile(q,[.005,.995],axis=0).T if len(q) else np.zeros((3,2))
        axes=[]
        for axis in (0,1):
            ai=ids[abs(n[ids,axis])>.75]
            zbin=np.unique(np.floor(p[ai,2]/.2).astype(int))
            axes.append({'axis':axis,'points':int(len(ai)),
                         'occupied_20cm_height_bins':len(zbin),
                         'observed_z_range':np.quantile(p[ai,2],[.01,.99]).tolist() if len(ai) else None})
        min_face_height_bins=max(5,int(np.ceil(.25*height/.2)))
        if any(row['occupied_20cm_height_bins']<min_face_height_bins for row in axes):
            reasons.append('missing_perpendicular_vertical_face_support')
        if len(q) and (raw_bounds[2,1]<room[2,0]+.65*height or np.ptp(raw_bounds[2])<.5*height):
            reasons.append('vertical_observation_span_too_short_for_room_member')
        record={'seed_component':k,'detected_xy_bounds':xy.ravel().round(5).tolist(),
                'persistent_cells':int(len(ij)),'max_occupied_10cm_height_bins':int(score[cc==k].max()),
                'median_occupied_10cm_height_bins':float(np.median(score[cc==k])),
                'strong_core_cells':int(strong[cc==k].sum()),
                'raw_support_points':int(len(ids)),
                'raw_point_index_sha256':hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                'raw_point_index_sample':ids[np.linspace(0,len(ids)-1,min(16,len(ids)),dtype=int)].tolist() if len(ids) else [],
                'raw_bounds_p005_p995':raw_bounds.ravel().tolist(),
                'perpendicular_normal_support':axes,
                'semantic_column_points':int((labels[ids]==column_id).sum()),
                'semantic_column_fraction':float((labels[ids]==column_id).mean()) if len(ids) else 0.,
                'source_class_counts':{str(class_names[i]):int((labels[ids]==i).sum()) for i in np.unique(labels[ids])},
                'semantic_confidence_mean':float(confidence[ids].mean()) if len(ids) else 0.,
                'semantic_confidence_is_not_accuracy':True}
        if reasons:
            record['rejection_reasons']=reasons;rejected.append(record);continue
        # The persistent footprint is a measured outer surface envelope. Snap
        # outward to the FDS grid; a nearby room wall may supply a missing back.
        snap_origin=np.asarray(geo.get('domain',[0,1,0,1,0,1])).reshape(3,2)[:2,0]
        xy=np.stack((np.floor((xy[:,0]-snap_origin+1e-7)/cell)*cell+snap_origin,
                     np.ceil((xy[:,1]-snap_origin-1e-7)/cell)*cell+snap_origin),axis=1)
        attachments=[]
        for axis in (0,1):
            for side in (0,1):
                gap=abs(xy[axis,side]-room[axis,side])
                # The terminal OPEN plane has no physical wall to attach to.
                shell_metrics=geo.get('metrics',{}).get('shell',{})
                opening_axis=shell_metrics.get('opening_axis')
                opening_axis={'x':0,'y':1}.get(opening_axis,opening_axis)
                opening_side={'min':0,'max':1}.get(shell_metrics.get('opening_side'),shell_metrics.get('opening_side'))
                is_open=axis==opening_axis and side==opening_side
                if not is_open and gap<=.35+1e-7:
                    attachments.append({'axis':axis,'side':side,'missing_back_gap_m':float(gap),
                                        'rule':'close_to_existing_room_wall_no_outside_extension'})
                    xy[axis,side]=room[axis,side]
        box=np.vstack((xy,room[2])).ravel().round(8).tolist()
        oid=f'column_{len(candidates)+1:03d}'
        record.update(object_id=oid,xb=box,attached_to_wall=attachments,
                      fitting_method='persistent_vertical_raw_XYZ_components_with_perpendicular_normals',
                      geometry_generated_from_semantic_bbox=False,
                      continuity_assumptions=['Fill rectangular prism interior and unobserved reverse surfaces.',
                        'Extend observed vertical member to existing floor and ceiling planes.'],
                      point_cloud_classification_retrained=False)
        candidates.append(record)
    return {'schema':'point_supported_structural_column_fit_v1','candidates':candidates,'rejected':rejected,
            'source_column_points':int((labels==column_id).sum()),
            'column_points_in_room':int((valid&(labels==column_id)).sum()),
            'parameters':{'detection_grid_m':detection_cell,'minimum_points_per_xyz_cell':3,
                'minimum_occupied_height_bins':threshold,'room_boundary_exclusion_m':.2,
                'continuation_occupied_height_bins':weak_threshold,
                'max_member_cross_section_m':1.8,'min_member_cross_section_m':.25,
                'maximum_wall_back_closure_m':.35,'neural_training_performed':False},
            'manual_ROI_used_for_positions_or_sizes':False,
            'candidate_generation':'geometry_first_raw_XYZ_and_normals',
            'neural_labels_used_for_candidate_positions_or_filtering':False,
            'neural_label_role':'read_only_semantic_distribution_diagnostics'}


def add_columns(result,fitted):
    """Reconcile columns with actual piecewise walls before adding furniture.

    A candidate mostly represented by wall solids is rejected as a boundary
    duplicate.  A protruding attached member keeps its measured regular prism;
    exact cuboid differences remove its overlapping wall cells. The union of
    retained walls and that column does not change, so this bookkeeping step
    cannot fill a wall jog or move a column.  Furniture then yields to columns
    as in the earlier structured geometry policy.
    """
    from repair import _subtract
    from geometry import _box_metrics
    from table_complete import _validate_geometry
    output=copy.deepcopy(result);g=output['geometry'];old=g['boxes'];fitted=copy.deepcopy(fitted)
    shell_kinds={'floor','ceiling','wall'}
    boxes=[];mapping={};collisions=[];wall_clipping=[]
    def volume(xb):
        a=np.asarray(xb,float).reshape(3,2)
        return float(np.prod(np.maximum(0,a[:,1]-a[:,0])))
    def overlap(a,b):
        a=np.asarray(a,float).reshape(3,2);b=np.asarray(b,float).reshape(3,2)
        return float(np.prod(np.maximum(0,np.minimum(a[:,1],b[:,1])-np.maximum(a[:,0],b[:,0]))))
    accepted=[];boundary_rejected=[]
    for row in fitted['candidates']:
        row=copy.deepcopy(row);whole=volume(row['xb'])
        intersections=[{'old_wall_box_index':i,'overlap_volume_m3':overlap(row['xb'],b['xb'])}
                       for i,b in enumerate(old) if b['kind']=='wall' and overlap(row['xb'],b['xb'])>1e-8]
        occupied=sum(v['overlap_volume_m3'] for v in intersections)
        fraction=occupied/max(whole,1e-12)
        row['actual_wall_compatibility']={'policy':copy.deepcopy(WALL_COMPATIBILITY),
            'proposed_prism_volume_m3':whole,'wall_occupied_volume_m3':occupied,
            'wall_occupied_fraction':fraction,'intersecting_actual_wall_boxes':intersections,
            'candidate_xb_unchanged':True}
        reasons=[]
        semantic_replacement=bool(row.get('semantic_column') and
            row.get('semantic_evidence_geometry_checks_passed') and row.get('allow_wall_identity_replacement'))
        row['actual_wall_compatibility']['semantic_wall_identity_replacement']=semantic_replacement
        if fraction>=WALL_COMPATIBILITY['wall_dominated_fraction_min']-1e-8 and not semantic_replacement:
            reasons.append('actual_wall_boundary_dominates_column_candidate')
        if any(overlap(row['xb'],b['xb'])>1e-8 for b in old if b['kind'] in {'floor','ceiling'}):
            reasons.append('column_candidate_crosses_existing_floor_or_ceiling_slab')
        if any(overlap(row['xb'],v['xb'])>1e-8 for v in accepted):
            reasons.append('column_candidate_overlaps_previously_accepted_member')
        if reasons:
            row['rejection_reasons']=list(row.get('rejection_reasons',[]))+reasons
            boundary_rejected.append(row)
        else:
            accepted.append(row)
    fitted['raw_geometric_candidate_count']=len(fitted['candidates'])
    fitted['candidates']=accepted
    fitted['rejected']=list(fitted.get('rejected',[]))+boundary_rejected
    fitted['actual_wall_compatibility_policy']=copy.deepcopy(WALL_COMPATIBILITY)
    fitted['wall_or_slab_conflict_rejections']=boundary_rejected
    for i,b in enumerate(old):
        if b['kind'] in shell_kinds:
            pieces=[b['xb']]
            if b['kind']=='wall':
                for row in accepted:
                    pieces=[part for current in pieces for part in _subtract(current,row['xb'])]
            mapping[i]=[]
            changed=len(pieces)!=1 or not np.allclose(pieces[0],b['xb'])
            for piece in pieces:
                child=copy.deepcopy(b);child['xb']=np.round(piece,8).tolist()
                if changed:
                    child['before_column_clip_xb']=copy.deepcopy(b['xb'])
                    child['structural_column_priority_clipping']=True
                    child['piecewise_wall_column_union_preserved']=True
                mapping[i].append(len(boxes));boxes.append(child)
            if changed:
                wall_clipping.append({'old_wall_box_index':i,'before_xb':b['xb'],
                    'remaining_xbs':pieces,'before_wall_volume_m3':volume(b['xb']),
                    'retained_wall_volume_m3':sum(volume(v) for v in pieces),
                    'subtracted_wall_volume_m3':volume(b['xb'])-sum(volume(v) for v in pieces),
                    'action':'exact_difference_of_actual_wall_and_unchanged_column_prism',
                    'solid_union_unchanged':True,'wall_or_column_shifted':False})
    column_indices=[]
    for row in fitted['candidates']:
        column_indices.append(len(boxes))
        boxes.append({'kind':'column','role':'room_structural_column','xb':row['xb'],
                      'rgb':[150,150,150],'opacity':1.,'object_id':row['object_id'],
                      'source':('explicit_neural_column_semantics_with_observed_vertical_faces' if row.get('semantic_column') else 'persistent_vertical_point_geometry_with_structural_continuity_assumption'),
                      'verified':False,'semantic_identity_verified':False,
                      'continuity_is_assumed':True,'evidence':copy.deepcopy(row)})
    for i,b in enumerate(old):
        if b['kind'] in shell_kinds:continue
        pieces=[b['xb']]
        for j in column_indices:
            pieces=[piece for current in pieces for piece in _subtract(current,boxes[j]['xb'])]
        mapping[i]=[]
        for piece in pieces:
            child=copy.deepcopy(b);child['xb']=np.round(piece,8).tolist()
            if len(pieces)!=1 or not np.allclose(piece,b['xb']):
                child['before_column_clip_xb']=copy.deepcopy(b['xb'])
                child['structural_column_priority_clipping']=True
            mapping[i].append(len(boxes));boxes.append(child)
        if len(pieces)!=1 or not np.allclose(pieces[0],b['xb']):
            collisions.append({'old_box_index':i,'object_id':b.get('object_id'),'role':b.get('role'),
                               'before_xb':b['xb'],'remaining_xbs':pieces,
                               'action':'subtract_column_occupied_cells_keep_remaining_furniture'})
    objects=[]
    for obj in g.get('template_objects',[]):
        old_indices=list(obj['box_indices'])
        obj=copy.deepcopy(obj)
        indices=[index for old_index in obj['box_indices'] for index in mapping.get(old_index,[])]
        obj['box_indices']=indices;obj['selected_parts']=[copy.deepcopy(boxes[index]) for index in indices]
        obj['parts']=len(indices)
        obj['column_priority_clip_applied']=any(old_index in {r['old_box_index'] for r in collisions} for old_index in old_indices)
        if obj['column_priority_clip_applied']:
            obj['simplified_template_complete']=False
            obj['column_clip_explanation']='A recovered structural member takes priority over overlapping furniture cells; the source four-corner table is preserved in the tables stage.'
        objects.append(obj)
    for row,index in zip(fitted['candidates'],column_indices):
        objects.append({'object_id':row['object_id'],'kind':'column','box_indices':[index],
                        'selected_parts':[copy.deepcopy(boxes[index])],'parts':1,
                        'verified':False,'identity':'room_structural_column_candidate',
                        'continuity_is_assumed':True,'evidence':copy.deepcopy(row)})
    g['boxes']=boxes;g['template_objects']=objects
    checks=_validate_geometry(g)
    g['schema']='regular_room_columns_and_four_corner_tables_v1'
    g['metrics']['columns']={'accepted':len(fitted['candidates']),'rejected':len(fitted['rejected']),
        'raw_geometric_candidates_before_actual_wall_check':fitted['raw_geometric_candidate_count'],
        'wall_or_slab_conflict_rejected':len(boundary_rejected),
        'wall_compatibility_policy':copy.deepcopy(WALL_COMPATIBILITY),
        'wall_clipping':wall_clipping,'actual_piecewise_wall_geometry_used':True,
        'furniture_clipping':collisions,'positions_from_raw_point_components':True,
        'building_member_continuity_is_assumed':True,'neural_training_performed':False,**checks}
    g['metrics'].update(_box_metrics(boxes,float(g['cell'])))
    g['assumptions']+=['Structural column cross-sections follow compact vertically persistent point components with two perpendicular normal directions.',
       'Column prism interiors, unobserved reverse faces and floor-to-ceiling extension use building-member continuity assumptions; these are not neural reconstruction.',
       'A column candidate whose volume is at least half occupied by actual wall solids is rejected as a wall/boundary duplicate. This conservative rule can reject a genuinely deeply embedded member.',
       'Accepted attached columns preserve their original regular prism coordinates. Intersecting wall cells are exactly subtracted and logged, preserving the solid union and existing wall jogs.',
       'Column occupied cells take priority over furniture; any intersecting furniture cells are explicitly subtracted and logged.']
    output['schema']='point_supported_columns_and_assumed_table_templates_v1'
    output['column_fit']=copy.deepcopy(fitted)
    output['after_regularization_counts']=dict(Counter(b['kind'] for b in boxes))
    output['training_performed_this_stage']=False
    output['scope']='Measured persistent vertical column candidates plus explicit structural continuity, retaining prior four-corner furniture approximation.'
    output.pop('export',None);output.pop('validation',None)
    return output


def _write_result(result,out,check,chid):
    from shell import _write_shell_fds
    from interior import _sha
    from fds_io import validate_fds
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    result['export']=_write_shell_fds(out/'model.fds',result['geometry'],chid or 'lab_columns')
    path=out/'model.fds'
    text=path.read_text(encoding='ascii')
    text=text.replace('Three-wall floor-supported room shell with open cut','Point-supported columns with user-requested four-corner table templates')
    text=('! COLUMNS: XY from persistent raw point geometry; prism/back/height closure is an engineering assumption.\n'
          '! TABLES: four floor-to-top corner legs are user-requested templates, not measured or learned supports.\n'
          '! No neural training was performed in this column recovery stage.\n')+text
    path.write_text(text,encoding='ascii');result['export']['sha256']=_sha(path)
    result['validation']=validate_fds(path,ROOT/'log/fds/columns'/result['export']['chid']) if check else {'success':None,'status':'not_run','geometry_only':True}
    (out/'candidate.json').write_text(json.dumps(result['column_fit'],ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    (out/'geometry.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    m=result['geometry']['metrics']['columns']
    (out/'summary.txt').write_text('\n'.join([
        f"恢复{m['accepted']}个房屋柱体候选；横截面由跨高度持续原始XYZ和双轴竖面法向拟合。",
        '本轮没有训练神经网络。原语义column类别存在横梁等误标，不直接整类包围成柱。',
        '柱身由地面连续至顶面，柱内实心及未扫到的背面按房屋构件连续性作明确建模假设。',
        f"家具冲突裁剪{len(m['furniture_clipping'])}处；最终OBST={len(result['geometry']['boxes'])}；FDS初始化={result['validation'].get('success')}。",
        '仅壳、原四角桌结果、原PLY和神经权重均保留。'])+'\n',encoding='utf8')
    if check and not result['validation'].get('success'):
        raise RuntimeError('FDS initialization failed; see geometry.json validation')
    return result


def build(input_json,prediction_dir,out,check=True,chid=None):
    from interior import _sha
    started=time.perf_counter();input_json=Path(input_json).resolve();out=Path(out).resolve()
    for name in ['origin_cloud','model','env','out/tables','out/repair']:
        if out.is_relative_to((ROOT/name).resolve()):raise ValueError('Use a separate column output directory')
    if out==input_json.parent or out.is_relative_to(input_json.parent):raise ValueError('Source results are read only')
    before=_sha(input_json);g=json.loads(input_json.read_text(encoding='utf-8-sig'))
    prediction_dir=Path(prediction_dir).resolve()
    report=json.loads((prediction_dir/'report.json').read_text(encoding='utf-8-sig'))
    if report.get('input_sha256')!=g.get('input_sha256'):
        raise ValueError('Prediction input hash differs from source geometry input')
    if report.get('checkpoint_sha256')!=g.get('model_checkpoint_sha256'):
        raise ValueError('Prediction checkpoint differs from source geometry semantics')
    pred=prediction_dir/'pred.npz'
    from build200 import _host_path
    source=Path(_host_path(g['source']))
    source_hash=_sha(source)
    if source_hash!=g.get('input_sha256'):
        raise ValueError('Actual original PLY hash differs from source geometry and prediction report')
    report_hash=_sha(prediction_dir/'report.json');prediction_hash=_sha(pred)
    with np.load(pred,allow_pickle=False) as d:
        if len(d['xyz'])!=g.get('point_count') or len(d['xyz'])!=report.get('point_count'):
            raise ValueError('Prediction point count differs from source geometry')
        fitted=fit_columns(g,d['xyz'],d['normal'],d['label'],d['confidence'],d['class_names'].tolist())
        from column_semantic import fit_columns as fit_semantic_columns
        fitted=fit_semantic_columns(g,d['xyz'],d['normal'],d['label'],d['confidence'],
                                   d['class_names'].tolist(),baseline=fitted)
    result=add_columns(g,fitted)
    result['source_geometry_file']=str(input_json);result['source_geometry_sha256']=before
    result['column_prediction_provenance']={'report_sha256':report_hash,
        'prediction_sha256':prediction_hash,'point_count':report['point_count'],
        'input_sha256':report['input_sha256'],'checkpoint_sha256':report['checkpoint_sha256']}
    if (_sha(prediction_dir/'report.json')!=report_hash or _sha(pred)!=prediction_hash or _sha(source)!=source_hash):
        raise RuntimeError('Read-only prediction report/cache or original PLY changed during column fitting')
    result['column_prediction_provenance']['source_prediction_and_original_unchanged']=True
    result['source_geometry_unchanged']=_sha(input_json)==before
    result['elapsed_s']=time.perf_counter()-started
    if not result['source_geometry_unchanged']:raise RuntimeError('Read-only source changed')
    return _write_result(result,out,check,chid)


def build_from_prediction(prediction_dir,out,cell=.1,source_backend='s3dis13',check=True,chid=None,review=None,support_model=None,room_mode='closed'):
    from table_complete import build_from_prediction as build_tables
    out=Path(out).resolve();intermediate=out.parent/'tables'
    if intermediate==out:raise ValueError('Column output must differ from tables intermediate')
    build_tables(prediction_dir,intermediate,cell=cell,source_backend=source_backend,check=False,
                 chid=(chid or 'lab_columns')+'_tables',review=review,support_model=support_model,room_mode=room_mode)
    return build(intermediate/'geometry.json',prediction_dir,out,check=check,chid=chid)


def review_plot(geometry,xyz,rgb,normal,fitted,out):
    """Draw measured RGB only, plus fitted column outlines, at three heights."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    p,_=local_data(geometry,xyz,normal)
    candidates=fitted['candidates']
    fig,axs=plt.subplots(len(candidates),3,figsize=(12,4*len(candidates)),squeeze=False)
    for row,item in enumerate(candidates):
        b=np.asarray(item['xb']).reshape(3,2)
        mask=np.all((p[:,:2]>=b[:2,0]-.4)&(p[:,:2]<=b[:2,1]+.4),axis=1)
        for col,(lo,hi) in enumerate([(.4,2.),(2.,4.),(4.,5.9)]):
            ax=axs[row,col]
            ids=np.flatnonzero(mask&(p[:,2]>=lo)&(p[:,2]<hi))
            if len(ids)>18000:ids=ids[np.linspace(0,len(ids)-1,18000,dtype=int)]
            ax.scatter(p[ids,0],p[ids,1],c=rgb[ids]/255,s=.5,rasterized=True)
            ax.add_patch(Rectangle(b[:2,0],b[0,1]-b[0,0],b[1,1]-b[1,0],fill=False,edgecolor='#e95f00',lw=1.8))
            ax.set_aspect('equal');ax.set_xlim(b[0,0]-.4,b[0,1]+.4);ax.set_ylim(b[1,0]-.4,b[1,1]+.4)
            ax.set_title(f"{item['object_id']} | raw RGB z={lo:g}..{hi:g}m")
            ax.grid(alpha=.15)
    fig.suptitle('Observed raw RGB points and fitted regular-prism outlines (orange)',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.98));fig.savefig(Path(out)/'review.png',dpi=150);plt.close(fig)


def fixtures():
    """Meaningful geometric fixtures: room columns versus sheets and furniture."""
    geo={'cell':.1,'transform':{'rotation_world_to_aligned':np.eye(3).tolist(),
        'origin_aligned':[0,0,0],'crop_bounds':[.1,14.2,.1,21.5,0,6.4]}}
    pts=[];norm=[]
    def face(axis,constant,other_lo,other_hi,zlo,zhi):
        a,z=np.meshgrid(np.arange(other_lo,other_hi,.025),np.arange(zlo,zhi,.035))
        q=np.zeros((a.size,3));q[:,axis]=constant;q[:,1-axis]=a.ravel();q[:,2]=z.ravel()
        v=np.zeros_like(q);v[:,axis]=1;pts.append(q);norm.append(v)
    # Two perpendicular faces from a free-standing and an attached column.
    for axis,constant,lo,hi in [(0,2.5,3.,3.6),(1,3.6,2.,2.6),
                                (0,13.7,8.,8.9),(1,8.9,13.7,14.2)]:
        face(axis,constant,lo,hi,.4,5.9)
    # Long partition, room wall, low furniture and a high horizontal beam.
    face(0,1.2,10.,14.,.4,5.9);face(0,.12,.2,20.,.4,5.9)
    face(0,7.,10.,11.,.2,1.1);face(1,14.,5.,11.,4.7,5.0)
    p=np.vstack(pts);n=np.vstack(norm);lab=np.zeros(len(p),dtype=np.uint8)
    r=fit_columns(geo,p,n,lab,np.ones(len(p)),['wall','column'])
    accepted=r['candidates']
    translated=copy.deepcopy(geo)
    offset=np.array([-20.,-30.,-5.])
    rb=np.asarray(geo['transform']['crop_bounds']).reshape(3,2)
    translated['transform']['crop_bounds']=(rb+offset[:,None]).ravel().tolist()
    tr=fit_columns(translated,p+offset,n,lab,np.ones(len(p)),['wall','column'])
    open_geo=copy.deepcopy(geo)
    open_geo['metrics']={'shell':{'opening_axis':'x','opening_side':'max'}}
    op=fit_columns(open_geo,p,n,lab,np.ones(len(p)),['wall','column'])
    # A normal is a direction, so its stored magnitude must not control
    # whether the same physical column is retained in another PLY exporter.
    scaled=fit_columns(geo,p,n*.12,lab,np.ones(len(p)),['wall','column'])
    half=fit_columns(geo,p[::2],n[::2],lab[::2],np.ones(len(p[::2])),['wall','column'])
    checks={'two_structural_columns_retained':len(accepted)==2,
            'partition_and_low_furniture_not_columns':len(accepted)==2 and all(v['xb'][0]>1.5 for v in accepted),
            'wall_attachment_not_outside_room':any(v['xb'][1]==14.2 for v in accepted),
            'continuity_explicit':all(v['continuity_assumptions'] for v in accepted),
            'semantic_column_label_not_required':all(v['semantic_column_points']==0 for v in accepted),
            'no_scene_ROIs':not r['manual_ROI_used_for_positions_or_sizes'],
            'negative_coordinate_translation_invariant':len(tr['candidates'])==len(accepted) and all(np.allclose(np.asarray(b['xb']).reshape(3,2)-offset[:,None],np.asarray(a['xb']).reshape(3,2)) for a,b in zip(accepted,tr['candidates'])),
            'metadata_OPEN_not_closed_as_wall':all(v['xb'][1]<14.2 for v in op['candidates']),
            'stored_normal_magnitude_does_not_change_geometry':len(scaled['candidates'])==len(accepted) and all(np.allclose(a['xb'],b['xb']) for a,b in zip(accepted,scaled['candidates'])),
            'half_density_columns_retained':len(half['candidates'])==len(accepted)}
    if not all(checks.values()):raise AssertionError(checks)
    return {'checks':checks,'passed':True,'fixture_points':len(p),'accepted':accepted,'rejected':r['rejected']}


def diagnostic(geometry, xyz, normal, labels, confidence, class_names, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p, n = local_data(geometry, xyz, normal)
    geo = geometry.get('geometry', geometry)
    bounds = np.asarray(geo['transform']['crop_bounds']).reshape(3, 2)
    valid = np.all((p >= bounds[:, 0]) & (p <= bounds[:, 1]), axis=1)
    column_id = list(class_names).index('column')
    col = valid & (labels == column_id)
    step=.1
    ix=np.floor((p[:,:2]-bounds[:2,0])/step+1e-9).astype(int)
    shape=tuple(np.ceil(np.diff(bounds[:2],axis=1).ravel()/step).astype(int)+1)
    fig, axs=plt.subplots(2,3,figsize=(15,15))
    summary={'source_column_points':int((labels==column_id).sum()),
             'column_points_in_room':int(col.sum()),'height_layers':[]}
    for ax,(lo,hi) in zip(axs.flat,[(0,1.5),(1.5,2.7),(2.7,4.2),(4.2,5.8),(5.8,6.4),(0,6.4)]):
        m=valid&(p[:,2]>=lo)&(p[:,2]<hi)&(abs(n[:,2])<.55)
        counts=np.zeros(shape,int); np.add.at(counts,tuple(ix[m].T),1)
        extent=(bounds[0,0],bounds[0,0]+shape[0]*step,bounds[1,0],bounds[1,0]+shape[1]*step)
        ax.imshow(np.log1p(counts).T,origin='lower',extent=extent,cmap='Greys',vmax=6,interpolation='nearest')
        cm=col&(p[:,2]>=lo)&(p[:,2]<hi)
        v=np.flatnonzero(cm)[::max(1,int(cm.sum()/2000))]
        ax.scatter(p[v,0],p[v,1],s=2,c='red',alpha=.5)
        ax.set_title(f'z={lo}-{hi} m; red=neural column ({cm.sum()})')
        ax.set_xlim(bounds[0,0]-.1,bounds[0,1]+.2);ax.set_ylim(bounds[1,0]-.1,bounds[1,1]+.2);ax.set_aspect('equal');ax.grid(alpha=.2)
        summary['height_layers'].append({'z':[lo,hi],'column_points':int(cm.sum()),'vertical_points':int(m.sum())})
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    fig.tight_layout();fig.savefig(out/'height_review.png',dpi=150);plt.close(fig)
    summary['class_counts_in_room']={str(name):int((valid&(labels==i)).sum()) for i,name in enumerate(class_names)}
    occ,_=_persistence(geometry,p,n)
    score=occ.sum(2)
    grown=ndimage.maximum_filter(occ,size=(3,3,1)).sum(2)
    fig,axs=plt.subplots(1,2,figsize=(11,13))
    for ax,im,title in zip(axs,[score,grown],['Raw persistent vertical cells','3x3 neighbour vertical occupancy']):
        ax.imshow(im.T,origin='lower',extent=extent,cmap='inferno',vmin=0,vmax=56,interpolation='nearest')
        ax.set_title(title);ax.set_xticks(np.arange(0,15));ax.set_yticks(np.arange(0,22));ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(out/'persistence.png',dpi=160);plt.close(fig)
    peaks=(grown==ndimage.maximum_filter(grown,size=5))&(grown>=35)
    cells=np.argwhere(peaks)
    summary['persistent_peaks']=[{'xy':(q*step+bounds[:2,0]).round(2).tolist(),'z_bins':int(grown[tuple(q)])} for q in cells]
    (out/'diagnostic.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    return summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=ROOT/'out/tables/lab/geometry.json')
    ap.add_argument('--pred',type=Path,default=ROOT/'test/lab_fit/lab/pred.npz')
    ap.add_argument('--out',type=Path,default=ROOT/'out/columns/lab')
    ap.add_argument('--chid',default='lab_columns')
    ap.add_argument('--no-check',action='store_true')
    ap.add_argument('--diagnostic-only',action='store_true')
    args=ap.parse_args()
    g=json.loads(args.input.read_text(encoding='utf8'))
    with np.load(args.pred) as d:
        summary=diagnostic(g,d['xyz'],d['normal'],d['label'],d['confidence'],d['class_names'].tolist(),args.out)
        p,n=local_data(g,d['xyz'],d['normal'])
        comps=explore_components(g,p,n)
        (args.out/'components.json').write_text(json.dumps(comps,indent=2),encoding='utf8')
        fitted=fit_columns(g,d['xyz'],d['normal'],d['label'],d['confidence'],d['class_names'].tolist())
        review_plot(g,d['xyz'],d['rgb'],d['normal'],fitted,args.out)
    (args.out/'fixtures.json').write_text(json.dumps(fixtures(),indent=2),encoding='utf8')
    if args.diagnostic_only:
        (args.out/'candidate.json').write_text(json.dumps(fitted,indent=2),encoding='utf8')
        print(json.dumps({'columns':len(fitted['candidates']),'diagnostic_only':True}))
    else:
        result=build(args.input,args.pred.parent,args.out,check=not args.no_check,chid=args.chid)
        print(json.dumps({'columns':len(result['column_fit']['candidates']),
                          'obst':len(result['geometry']['boxes']),
                          'FDS':result['validation'].get('success')}))


if __name__=='__main__':
    main()
