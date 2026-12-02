"""Observed non-convex room footprint and piecewise Cartesian walls.

No scene names, annotated instance boxes, convex hulls or global four-wall
rectangle determine the result. Wall planes constrain a small occupancy-grid
regularization of measured floor/ceiling support. Offsets remain separate.
Unobserved boundaries and the slab thickness are explicit engineering priors.
"""
from __future__ import annotations
import copy
from collections import Counter
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

POLICY={'version':'measured_nonconvex_outline_v3','plane_bin_m':.05,
 'plane_band_m':.12,'wall_along_bin_m':.20,'maximum_jamb_bridge_m':1.20,
 'minimum_plane_area_m2':.60,'minimum_segment_length_m':.45,
 'minimum_vertical_span_fraction':.55,'wall_end_height_fraction':.20,'footprint_close_radius_m':.20,
 'footprint_expand_m':.20,'plane_side_test_m':1.,
 'maximum_opposite_floor_cells_for_outer_wall':3,'minimum_room_component_area_m2':.40,
 'local_wall_histogram_window_m':2.5,'local_wall_histogram_stride_m':1.5}

def rectangles(mask):
    """Exact disjoint rectangle cover, merging equal runs in adjacent rows."""
    def cover(m):
        live={};done=[]
        for i,row in enumerate(m):
            edges=np.diff(np.r_[False,row,False].astype(np.int8))
            runs=list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))
            current={}
            for a,b in runs:
                old=live.pop((int(a),int(b)),None)
                current[(int(a),int(b))]=[old[0] if old else i,i+1,int(a),int(b)]
            done.extend(live.values());live=current
        done.extend(live.values());return done
    a=cover(mask);b=[[c,d,a,b] for a,b,c,d in cover(mask.T)]
    return a if len(a)<=len(b) else b

def _unit(n):
    n=np.array(n,float,copy=True);length=np.linalg.norm(n,axis=1)
    valid=np.isfinite(n).all(1)&(length>1e-8)
    n[valid]/=length[valid,None];n[~valid]=0
    return n

def wall_segments(points,labels,confidence,normals,height,cell):
    p=np.asarray(points,float);n=_unit(normals);labels=np.asarray(labels)
    semantic=np.isin(labels,[2,5,6,11])&(np.asarray(confidence)>=.30)
    semantic&=(p[:,2]>=.10)&(p[:,2]<=height-.05)
    out=[]
    for axis in (0,1):
        ids=np.flatnonzero(semantic&(np.abs(n[:,axis])>=.75))
        if len(ids)<40:continue
        q=p[ids];bins=np.floor(q[:,axis]/.05).astype(int)
        first,last=int(bins.min()),int(bins.max())
        histogram=np.bincount(bins-first,minlength=last-first+1).astype(float)
        smoothed=ndimage.gaussian_filter1d(histogram,1.)
        def peak_ids(h):
            # Peak proposals must not depend on an unrelated dense wall's
            # count. The later measured span/area/junction tests decide which
            # planes are usable; a global percentage suppresses sparse returns.
            return find_peaks(np.r_[0.,h,0.],distance=3,prominence=5.)[0]-1
        candidates=set(map(int,peak_ids(smoothed)))
        # A long densely scanned rear wall must not suppress a shorter return
        # or offset wall elsewhere. Local along-wall histograms propose peaks;
        # every candidate is subsequently validated on actual plane support.
        u=1-axis
        for start in np.arange(np.floor(q[:,u].min()/1.5)*1.5,q[:,u].max(),1.5):
            local=(q[:,u]>=start)&(q[:,u]<start+2.5)
            if local.sum()<40:continue
            h=np.bincount(bins[local]-first,minlength=last-first+1).astype(float)
            candidates.update(map(int,peak_ids(ndimage.gaussian_filter1d(h,1.))))
        peaks=sorted((x for x in candidates if 0<=x<len(smoothed)),key=lambda x:-smoothed[x])
        kept=[]
        for peak in peaks:
            center=(first+peak+.5)*.05
            if any(abs(center-old)<max(cell,.075) for old in kept):continue
            near=ids[np.abs(q[:,axis]-center)<=.12]
            if len(near)<40:continue
            s=p[near];u=1-axis
            pos=float(np.median(s[:,axis]))
            # A broad axis histogram alone is not evidence for a flat wall.
            # Refine its consensus before connecting it across room height.
            near=near[np.abs(s[:,axis]-pos)<=.07]
            if len(near)<40:continue
            s=p[near]
            zlo,zhi=np.quantile(s[:,2],[.03,.97])
            if zhi-zlo<max(.75,.55*height):continue
            # An isolated mid-height whiteboard must not become a room wall.
            if zlo>.20*height or zhi<.80*height:continue
            pos=float(np.median(s[:,axis]));kept.append(pos)
            ub=np.floor(s[:,u]/.20).astype(int);ulo,uhi=int(ub.min()),int(ub.max())
            zb=np.floor(s[:,2]/.20).astype(int)
            vertical=np.unique(np.column_stack([ub,zb]),axis=0)
            count=np.bincount(vertical[:,0]-ulo,minlength=uhi-ulo+1)
            presence=count>=max(2,int(np.ceil(.25*height/.2)))
            bridge=max(1,int(round(1.2/.2)))
            presence=ndimage.binary_closing(np.pad(presence,(bridge,bridge)),structure=np.ones(bridge,bool))[bridge:-bridge]
            # Keep original measured columns, including sparse end jambs.
            presence|=count>=max(2,int(np.ceil(.25*height/.2)))
            cc,num=ndimage.label(presence)
            for group in range(1,num+1):
                slots=np.flatnonzero(cc==group)
                selected=near[(ub>=ulo+slots[0])&(ub<=ulo+slots[-1])]
                if len(selected)<25:continue
                v=p[selected]
                residual=float(np.quantile(np.abs(v[:,axis]-np.median(v[:,axis])),.90))
                if residual>.05:continue
                lo,hi=np.quantile(v[:,u],[.01,.99]);za,zz=np.quantile(v[:,2],[.02,.98])
                area=(hi-lo)*(zz-za)
                if hi-lo<.45 or area<.60 or zz-za<max(.7,.55*height):continue
                if za>.20*height or zz<.80*height:continue
                out.append({'segment_id':f'wall_plane_{len(out)+1:03d}','axis':axis,
                    'plane_m':float(np.median(v[:,axis])),'along_axis':u,
                    'along_bounds_m':[float(lo),float(hi)],'raw_support_points':len(selected),
                    'vertical_observed_range_m':[float(za),float(zz)],
                    'axis_plane_residual_p90_m':residual,
                    'source':'predicted_structural_semantics_and_normal_plane',
                    'ground_truth_used':False})
    unique=[]
    for segment in out:
        a,b=segment['along_bounds_m']
        duplicate=False
        for other in unique:
            c,d=other['along_bounds_m']
            shared=max(0.,min(b,d)-max(a,c))
            if (segment['axis']==other['axis'] and
                abs(segment['plane_m']-other['plane_m'])<max(2*cell,.15) and
                shared>=.8*min(b-a,d-c)):
                duplicate=True;break
        if not duplicate:unique.append(segment)
    out=unique
    # Endpoints may meet a measured perpendicular wall within 35 cm. This
    # closes scanner edge noise, never merges parallel offset wall planes.
    for s in out:
        bounds=s['along_bounds_m'][:]
        for j,value in enumerate(bounds):
            possible=[]
            for other in out:
                if other['axis']==s['axis']:continue
                a,b=other['along_bounds_m']
                if a-.35<=s['plane_m']<=b+.35 and abs(other['plane_m']-value)<=.35:
                    possible.append(other['plane_m'])
            if possible:bounds[j]=min(possible,key=lambda v:abs(v-value))
        if bounds[1]>bounds[0]:s['along_bounds_m']=bounds
    return out

def build(base,points,floor_mask,labels,confidence,normals,cell=.1):
    """Replace the bounding rectangle by a measured, non-convex shell."""
    result=copy.deepcopy(base);p=np.asarray(points,float);n=_unit(normals)
    cell=float(cell);height=round(base['metrics']['room_inner_dimensions_m']['height']/cell)*cell
    floor=np.asarray(floor_mask,bool)
    ceiling=(np.asarray(labels)==0)&(np.asarray(confidence)>=.30)&(np.abs(p[:,2]-height)<=.22)&(abs(n[:,2])>=.65)
    ids=np.flatnonzero(floor|ceiling)
    if len(ids)<100:raise ValueError('Observed footprint has fewer than 100 floor/ceiling points')
    occupied=np.unique(np.floor(p[ids,:2]/cell).astype(np.int32),axis=0)
    lo,hi=np.quantile(occupied,[.001,.999],axis=0)
    lo=np.floor(lo).astype(int)-5;hi=np.ceil(hi).astype(int)+6
    shape=hi-lo
    if np.prod(shape,dtype=np.int64)>4_000_000:raise ValueError('Observed footprint exceeds safe grid size; split by documented physical rooms')
    seed=np.zeros(shape,bool)
    good=((occupied>=lo)&(occupied<hi)).all(1);v=occupied[good]-lo;seed[tuple(v.T)]=True
    close=max(1,int(round(.20/cell)))
    mask=ndimage.binary_closing(seed,structure=np.ones((3,3)),iterations=close)
    mask=ndimage.binary_fill_holes(mask)
    mask=ndimage.binary_dilation(mask,structure=np.ones((3,3)),iterations=close)
    segments=wall_segments(p,labels,confidence,n,height,cell)
    # Equal-voxel floor support selects the interior side. A wall with floor
    # support on both sides remains an internal partition, not a global clip.
    floor_xy=np.unique(np.floor(p[floor,:2]/.15).astype(int),axis=0)*.15+.075
    gx=(lo[0]+np.arange(shape[0])+.5)*cell
    gy=(lo[1]+np.arange(shape[1])+.5)*cell
    xx,yy=np.meshgrid(gx,gy,indexing='ij');coords=[xx,yy]
    strips=[]
    for s in segments:
        axis=s['axis'];u=1-axis;plane=round(s['plane_m']/cell)*cell
        a,b=s['along_bounds_m'];a=round(a/cell)*cell;b=round(b/cell)*cell
        within=(floor_xy[:,u]>=a)&(floor_xy[:,u]<=b)
        delta=floor_xy[:,axis]-s['plane_m']
        negative=int((within&(delta<-.12)).sum())
        positive=int((within&(delta>.12)).sum())
        # Unequal scanning density does not make measured floor disappear.
        # Any substantial floor support on BOTH sides makes a partition.
        # This also preserves adjacent connected spaces in a full capture.
        side=1 if positive>=6 and negative<=3 else (-1 if negative>=6 and positive<=3 else 0)
        s.update(snapped_plane_m=round(plane,8),snapped_along_bounds_m=[round(a,8),round(b,8)],
          floor_support_negative_cells=negative,floor_support_positive_cells=positive,interior_side=side)
        if side:
            region=(coords[u]>=a)&(coords[u]<b)
            outside=coords[axis]<plane if side>0 else coords[axis]>=plane
            mask[region&outside]=False
            wlo,whi=(plane-2*cell,plane) if side>0 else (plane,plane+2*cell)
        else:wlo,whi=plane-cell,plane+cell
        s['solid_normal_bounds_m']=[round(wlo,8),round(whi,8)]
        strips.append((s,((coords[u]>=a)&(coords[u]<b)&(coords[axis]>=wlo)&(coords[axis]<whi))))
    groups,count=ndimage.label(mask,np.ones((3,3)))
    areas=np.bincount(groups.ravel());keep=np.flatnonzero(areas>=max(4,int(.4/cell**2)))
    keep=keep[keep!=0];mask=np.isin(groups,keep)
    if mask.sum()*cell**2<1.:raise ValueError('Observed non-convex footprint is smaller than 1 square metre')
    footprint_cells=np.argwhere(mask)
    innerlo=(lo+footprint_cells.min(0))*cell;innerhi=(lo+footprint_cells.max(0)+1)*cell
    wall=ndimage.binary_dilation(mask,structure=np.ones((3,3)),iterations=2)&~mask
    for s,strip in strips:wall|=strip
    # Interior measured walls have priority over floor air. Their cells form
    # solid vertical columns, while the slab below remains continuous.
    mask&=~wall
    slab=mask|wall
    boxes=[]
    def emit(kind,area,zrange,role):
        for a,b,c,d in rectangles(area):
            xb=[(lo[0]+a)*cell,(lo[0]+b)*cell,(lo[1]+c)*cell,(lo[1]+d)*cell,*zrange]
            boxes.append({'kind':kind,'xb':np.round(xb,8).tolist(),'role':role,
                'rgb':[170,170,170],'opacity':.4,'source':'observed_nonconvex_footprint_and_piecewise_wall_planes',
                'outline_is_not_a_convex_hull':True})
    emit('floor',slab,[-2*cell,0.],'flat_nonconvex_floor')
    emit('wall',wall,[0.,height],'piecewise_wall')
    emit('ceiling',slab,[height,height+2*cell],'flat_nonconvex_ceiling')
    # Tight rectangular MESH encloses an explicitly non-rectangular room.
    filled=np.argwhere(slab);lower=(lo+filled.min(0))*cell;upper=(lo+filled.max(0)+1)*cell
    domain=np.array([[lower[0],upper[0]],[lower[1],upper[1]],[-2*cell,height+2*cell]])
    result['boxes']=boxes;result['domain']=np.round(domain.ravel(),8).tolist()
    result['mesh_ijk']=np.rint(np.diff(domain,axis=1).ravel()/cell).astype(int).tolist()
    # The detector's XY scope is the supported footprint BEFORE internal wall
    # cells are subtracted, rather than a bbox of the remaining free fragments.
    result['transform']['crop_bounds']=np.round([innerlo[0],innerhi[0],innerlo[1],innerhi[1],0.,height],8).tolist()
    result['wall_segments']=segments
    outline={'policy':POLICY,'grid_m':cell,'grid_origin_m':(lo*cell).tolist(),'grid_shape':shape.tolist(),
        'interior_rectangles_ij':rectangles(mask),'slab_rectangles_ij':rectangles(slab),
        'interior_area_m2':float(mask.sum()*cell**2),'bounding_rectangle_area_m2':float(np.prod(innerhi-innerlo)),
        'nonrectangular_area_fraction':float(1-mask.sum()*cell**2/np.prod(innerhi-innerlo)),
        'observed_floor_points':int(floor.sum()),'observed_ceiling_points':int(ceiling.sum()),
        'supported_wall_plane_segments':len(segments),'convex_hull_used':False,
        'parallel_offset_planes_merged':False,'unobserved_perimeter_is_assumed':True,
        'connected_room_footprints':len(keep),'floor_is_flat_but_not_forced_rectangular':True}
    result['metrics']['outline']=outline
    result['metrics']['room_inner_dimensions_m']={'width':float(innerhi[0]-innerlo[0]),'length':float(innerhi[1]-innerlo[1]),'height':height}
    retained=(p[:,0]>=innerlo[0])&(p[:,0]<=innerhi[0])&(p[:,1]>=innerlo[1])&(p[:,1]<=innerhi[1])
    retained&=(p[:,2]>=-.1)&(p[:,2]<=height+.1)
    result['metrics'].update(retained_room_points=int(retained.sum()),
      retained_point_count_bounds=np.round([innerlo[0],innerhi[0],innerlo[1],innerhi[1],-.1,height+.1],8).tolist(),
      retained_point_count_definition='Observed points inside the regularized footprint bounding rectangle and fitted slab elevation range; not a claim of free-air occupancy or complete capture coverage',
      omitted_points_outside_shell_extent=int((~retained).sum()))
    result['metrics']['outline']['detector_crop_scope']='supported footprint bbox before internal-wall subtraction'
    result['metrics']['outline']['raw_XY_points_inside_detector_scope_fraction']=float(((p[:,:2]>=innerlo)&(p[:,:2]<=innerhi)).all(1).mean())
    result['metrics']['shell'].update(boundary_policy='observed_nonconvex_piecewise_walls',
      wall_shape='piecewise_observed',rectangular_wall_completion_removed=True,
      convex_hull_used=False,observed_wall_segment_count=len(segments),
      wall_corner_rule='union occupied wall cells decomposed into disjoint rectangles; slabs touch bottom/top')
    result['schema']='observed_nonconvex_piecewise_room_shell_v1'
    result['assumptions']=[
      'Room boundaries follow measured floor/ceiling footprint and separate supported vertical wall planes; no convex hull or single four-wall rectangle is used.',
      'Sparse scan pinholes and small gaps are regularized on a Cartesian grid. Supported wall offsets constrain this operation; unobserved perimeter sections remain assumptions.',
      'Flat floor and ceiling have the observed non-convex footprint. Their elevation and two-cell thickness are engineering approximations.',
      'Unknown door states remain separate from opening geometry. Door/window element recovery is a later explicit stage.',
      'The MESH is rectangular while the room footprint can be non-rectangular; unmodelled neighboring/exterior regions are not measured rooms or verified ventilation boundaries.',
      'This is geometric regularization of observations, not neural completion or a validated fire scenario.']
    result['metrics']['counts_by_kind']=dict(Counter(b['kind'] for b in boxes))
    result['metrics']['box_count']=len(boxes)
    return result
