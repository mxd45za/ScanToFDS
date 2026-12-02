"""Separate measured horizontal chair-seat evidence without per-scene counts.

Only XY samples are accepted. No labels, annotations, case names, furniture
centres, expected chair counts, or training targets are read. The caller still
checks seat height, semantic identity, planarity, dimensions and collisions.

The former 3x3 closing could join neighbouring seats. Here measured 8-connected
components are used first. Small disconnected fragments can only join a compact
neighbour; two already supported seat-sized components are never joined. A
large, narrow-neck component is separated using distance-transform cores only
when *every* resulting child has two-dimensional, compact measured support.
An ambiguous broad component stays unsplit rather than inventing chair count.
"""
from __future__ import annotations

from collections import Counter
import heapq
import math
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree

POLICY = {
    'version': 'measured_seat_necks_v1',
    'raw_connectivity': '8_neighbours_without_binary_closing',
    'fragment_gap_max_m': .12,
    'fragment_union_long_side_max_m': .85,
    'fragment_union_area_max_m2': .60,
    'fragment_union_coverage_min': .20,
    'fragment_growth_max_for_supported_parent': 1.8,
    'two_dimensional_support_short_side_min_m': .18,
    'supported_seat_short_side_min_m': .20,
    'supported_seat_long_side_max_m': .85,
    'supported_seat_area_max_m2': .60,
    'supported_seat_coverage_min': .20,
    'compact_parent_coverage_min': .65,
    'neck_core_clearance_m': .12,
    'neck_core_cells_min': 3,
    'core_separation_min_m': .28,
    'max_raster_cells': 2_000_000,
    'holes_filled_for_distance_only': True,
    'maximum_expected_chair_count': None,
    'ground_truth_or_manual_ROI_read': False,
}


def _measure(xy, step):
    """Rotation-independent minimum rectangle, plus observed cell coverage."""
    q=np.asarray(xy,float)
    if not len(q):
        return {'short_side_m':0.,'long_side_m':0.,'area_m2':0.,'coverage':0.,'points':0}
    unique=np.unique(q,axis=0)
    if len(unique)<3:
        extent=np.ptp(unique,axis=0) if len(unique) else np.zeros(2)
        short,long=sorted(map(float,extent));area=short*long
    else:
        try:
            h=unique[ConvexHull(unique).vertices]
            edge=np.roll(h,-1,axis=0)-h
            angles=np.unique(np.round(np.mod(np.arctan2(edge[:,1],edge[:,0]),math.pi/2),10))
            candidates=[]
            for angle in angles:
                ca,sa=np.cos(angle),np.sin(angle)
                local=h@np.array([[ca,-sa],[sa,ca]])
                sides=np.ptp(local,axis=0)
                candidates.append((float(np.prod(sides)),float(min(sides)),float(max(sides))))
            area,short,long=min(candidates)
        except QhullError:
            short=0.;long=float(np.max(np.linalg.norm(unique-unique[0],axis=1)));area=0.
    observed_cells=len(np.unique(np.floor(q/step).astype(np.int64),axis=0))
    return {'short_side_m':float(short),'long_side_m':float(long),'area_m2':float(area),
            'coverage':min(1.,observed_cells*step*step/max(area,step*step)),
            'observed_cells':observed_cells,'points':len(q)}


def _supported(measure, minimum):
    return (measure['points']>=minimum
        and measure['short_side_m']>=POLICY['supported_seat_short_side_min_m']
        and measure['long_side_m']<=POLICY['supported_seat_long_side_max_m']
        and measure['area_m2']<=POLICY['supported_seat_area_max_m2']
        and measure['coverage']>=POLICY['supported_seat_coverage_min'])


def _fragment_groups(xy, labels, step, minimum):
    """Join fragmented evidence, never join two independently supported seats."""
    groups=[np.flatnonzero(labels==i) for i in sorted(set(map(int,labels))) if i]
    metrics=[_measure(xy[g],step) for g in groups]
    # Only nearby bounding boxes are queried. The exact gap uses measured points.
    edges=[]
    for i,a in enumerate(groups):
        for j in range(i):
            if _supported(metrics[i],minimum) and _supported(metrics[j],minimum):continue
            lo=np.maximum(xy[a].min(0),xy[groups[j]].min(0))
            hi=np.minimum(xy[a].max(0),xy[groups[j]].max(0))
            if np.linalg.norm(np.maximum(0,lo-hi))>POLICY['fragment_gap_max_m']:continue
            distance=float(cKDTree(xy[groups[j]]).query(xy[a],k=1)[0].min())
            if distance<=POLICY['fragment_gap_max_m']:edges.append((distance,j,i))
    parent=list(range(len(groups)));joined=[]
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    for distance,aa,bb in sorted(edges):
        a,b=find(aa),find(bb)
        if a==b:continue
        ma,mb=metrics[a],metrics[b]
        if _supported(ma,minimum) and _supported(mb,minimum):continue
        combined=np.sort(np.concatenate([groups[a],groups[b]]));m=_measure(xy[combined],step)
        if (m['long_side_m']>POLICY['fragment_union_long_side_max_m']
            or m['area_m2']>POLICY['fragment_union_area_max_m2']
            or m['coverage']<POLICY['fragment_union_coverage_min']):continue
        supported=[v for v in (ma,mb) if _supported(v,minimum)]
        if supported and m['area_m2']>supported[0]['area_m2']*POLICY['fragment_growth_max_for_supported_parent']:continue
        parent[b]=a;groups[a]=combined;metrics[a]=m
        joined.append({'first_raw_component':aa,'second_raw_component':bb,'measured_gap_m':distance,
                       'combined_points':len(combined),'measure':m})
    return [groups[i] for i in range(len(groups)) if find(i)==i],joined


def _split_necks(xy, indices, step, minimum):
    q=xy[indices];measurement=_measure(q,step)
    report={'input_points':len(indices),'input_measure':measurement,'action':'unsplit'}
    # A compact, well-covered parent already explains a single seat. Internal
    # holes or raster aliasing must not manufacture additional objects in it.
    if (_supported(measurement,minimum)
        and measurement['coverage']>=POLICY['compact_parent_coverage_min']):
        report['reason']='compact_measured_parent';return [indices],report
    grid=np.floor(q/step).astype(np.int64);origin=grid.min(0)-2;cell=grid-origin
    shape=tuple((cell.max(0)+3).astype(int))
    if np.prod(shape,dtype=np.int64)>POLICY['max_raster_cells']:
        report['reason']='raster_guard';return [indices],report
    image=np.zeros(shape,bool);image[tuple(cell.T)]=True
    # Join only the fragments already admitted by compact measured evidence.
    # Filling enclosed holes changes the distance diagnostic, not point rows.
    image=ndimage.binary_fill_holes(image)
    distance=ndimage.distance_transform_edt(image)*step
    core_image=distance>=POLICY['neck_core_clearance_m']-1e-8
    labels,count=ndimage.label(core_image,structure=np.ones((3,3),bool))
    cores=[]
    for i in range(1,count+1):
        coords=np.argwhere(labels==i)
        if len(coords)<POLICY['neck_core_cells_min']:continue
        value=distance[tuple(coords.T)];peak=float(value.max());peak_coords=coords[value>=peak-1e-8]
        center=np.mean(peak_coords,axis=0)
        cores.append({'pixels':coords,'center':center,'peak_clearance_m':peak})
    # If several erosion pieces are less than one small seat width apart they
    # are not independent seat evidence. Keep the strongest; ties are stable.
    selected=[]
    for core in sorted(cores,key=lambda x:(-x['peak_clearance_m'],-len(x['pixels']),tuple(x['center']))):
        if any(np.linalg.norm(core['center']-old['center'])*step<POLICY['core_separation_min_m'] for old in selected):continue
        selected.append(core)
    report['distance_cores']=[{'center_xy_m':((v['center']+origin)*step).tolist(),
        'peak_clearance_m':v['peak_clearance_m'],'cells':len(v['pixels'])} for v in selected]
    if len(selected)<2:
        report['reason']='no_multiple_separated_seat_cores';return [indices],report
    markers=np.zeros(shape,np.int32)
    for i,core in enumerate(selected,1):markers[tuple(core['pixels'].T)]=i
    # Deterministic multi-source geodesic growth is confined to the measured
    # component and enclosed holes. In contrast to integer watershed tie paths,
    # one marker cannot leak around the outside and claim a distant seat edge.
    basin=markers.copy();cost=np.full(shape,np.inf);queue=[]
    for a,b in np.argwhere(markers):
        cost[a,b]=0.;heapq.heappush(queue,(0.,int(markers[a,b]),int(a),int(b)))
    offsets=[(a,b,math.hypot(a,b)*step) for a in (-1,0,1) for b in (-1,0,1) if a or b]
    while queue:
        value,owner,a,b=heapq.heappop(queue)
        if value>cost[a,b]+1e-10 or owner!=basin[a,b]:continue
        for da,db,length in offsets:
            x,y=a+da,b+db
            if x<0 or y<0 or x>=shape[0] or y>=shape[1] or not image[x,y]:continue
            proposal=value+length*(1+.5*step/max(distance[x,y],step))
            if proposal<cost[x,y]-1e-10:
                cost[x,y]=proposal;basin[x,y]=owner
                heapq.heappush(queue,(proposal,owner,x,y))
    assignment=basin[tuple(cell.T)]
    if np.any(assignment==0):
        report['reason']='disconnected_fragment_without_distance_core';return [indices],report
    output=[indices[assignment==i] for i in range(1,len(selected)+1)]
    child_measures=[_measure(xy[g],step) for g in output]
    report['proposed_children']=child_measures
    if not all(_supported(v,minimum) for v in child_measures):
        report['reason']='split_children_lack_compact_2d_measured_support';return [indices],report
    if sum(map(len,output))!=len(indices):raise AssertionError('Seat split lost source rows')
    report.update(action='split',reason='multiple_compact_measured_cores_across_narrow_necks',children=len(output))
    return output,report


def split_seat_components(xy, step=.06, minimum=24):
    """Return disjoint index arrays into *xy*, plus JSON-serializable diagnostics.

    ``step`` is the physical raster size in metres; points are never generated,
    translated, or relabelled. Narrow fragments with no 2D seat support are
    rejected. Other identity/dimension checks remain the caller's responsibility.
    """
    xy=np.asarray(xy,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2:raise ValueError('Seat evidence must be N by 2 XY')
    if not np.isfinite(xy).all():raise ValueError('Seat evidence contains non-finite XY')
    if not np.isfinite(step) or step<=0 or minimum<1:raise ValueError('Invalid physical grid or minimum')
    diagnostics={'policy':dict(POLICY),'step_m':float(step),'minimum_points':int(minimum),
                 'input_points':len(xy),'components':[],'fragment_joins':[]}
    if not len(xy):diagnostics.update(raw_components=0,output_groups=0);return [],diagnostics
    grid=np.floor(xy/step).astype(np.int64);cell=grid-grid.min(0)+1;shape=tuple((cell.max(0)+2).astype(int))
    if np.prod(shape,dtype=np.int64)>POLICY['max_raster_cells']:
        diagnostics.update(raw_components=0,output_groups=0,reason='raster_guard');return [],diagnostics
    image=np.zeros(shape,bool);image[tuple(cell.T)]=True
    labels,count=ndimage.label(image,structure=np.ones((3,3),bool))
    raw=labels[tuple(cell.T)];parents,joins=_fragment_groups(xy,raw,step,minimum)
    diagnostics.update(raw_components=int(count),fragment_joins=joins)
    output=[]
    for indices in parents:
        measure=_measure(xy[indices],step)
        if len(indices)<minimum:
            diagnostics['components'].append({'input_points':len(indices),'input_measure':measure,
                'action':'reject','reason':'too_few_measured_points'});continue
        if measure['short_side_m']<POLICY['two_dimensional_support_short_side_min_m']:
            diagnostics['components'].append({'input_points':len(indices),'input_measure':measure,
                'action':'reject','reason':'narrow_fragment_without_2d_seat_support'});continue
        groups,record=_split_necks(xy,indices,step,minimum)
        diagnostics['components'].append(record);output.extend(groups)
    output=sorted(output,key=lambda g:(-len(g),int(g.min())))
    if output:
        joined=np.concatenate(output)
        if len(np.unique(joined))!=len(joined):raise AssertionError('Seat components overlap')
    diagnostics.update(output_groups=len(output),output_points=sum(map(len,output)),
        actions=dict(Counter(v['action'] for v in diagnostics['components'])))
    return output,diagnostics
