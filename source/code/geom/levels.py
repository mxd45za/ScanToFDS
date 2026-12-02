"""Audit semantic slab levels against large observed horizontal planes.

This is a fixed geometric boundary prior, not neural completion. Tiny ledges
cannot select floor/ceiling; low-confidence semantic errors cannot silently
discard a larger supported plane near the bottom/top of the capture.
"""
import copy
import numpy as np
from scipy.signal import find_peaks

POLICY={'version':'spatially_weighted_horizontal_boundary_planes_v1',
 'horizontal_normal_min':.80,'xy_occupancy_m':.10,'z_bin_m':.05,
 'plane_inlier_band_m':.08,'minimum_area_m2':1.,
 'minimum_fraction_of_largest_region_plane':.25,'minimum_xy_span_m':.8,
 'minimum_level_disagreement_m':.20,'maximum_residual_p95_m':.08}

def refine(points,normals,kind,initial_value,initial_info,cell=.1):
    p=np.asarray(points,float);n=np.asarray(normals,float)
    length=np.linalg.norm(n,axis=1)
    valid=np.isfinite(n).all(1)&(length>1e-8)
    valid&=np.divide(abs(n[:,2]),length,out=np.zeros_like(length),where=length>1e-8)>=.80
    low,high=np.quantile(p[:,2],[.005,.995]);floor=kind=='floor'
    valid&=p[:,2]<=low+.45*(high-low) if floor else p[:,2]>=low+.55*(high-low)
    q=p[valid]
    info=copy.deepcopy(initial_info)
    if len(q)<100:return initial_value,info
    # Equal spatial weight makes this independent of scanner station density.
    grid=np.floor(q/np.array([.1,.1,.05])).astype(np.int64)
    occupied=np.unique(grid,axis=0)
    zbin=occupied[:,2];first,last=int(zbin.min()),int(zbin.max())
    histogram=np.bincount(zbin-first,minlength=last-first+1).astype(float)
    h=np.convolve(histogram,[1.,2.,1.],mode='same')
    peaks=find_peaks(np.r_[0.,h,0.],distance=3,prominence=3.)[0]-1
    candidates=[]
    for peak in peaks:
        if not 0<=peak<len(h):continue
        z=(first+peak+.5)*.05
        near=q[abs(q[:,2]-z)<=.08]
        if len(near)<100:continue
        value=float(np.median(near[:,2]));residual=float(np.quantile(abs(near[:,2]-value),.95))
        xy=np.unique(np.floor(near[:,:2]/.1).astype(np.int64),axis=0)
        area=len(xy)*.01
        span=np.diff(np.quantile(near[:,:2],[.01,.99],axis=0),axis=0)[0]
        if area<1. or min(span)<.8 or residual>.08:continue
        candidates.append({'level_world_aligned':value,'occupied_xy_area_m2':float(area),
            'support_points':len(near),'residual_p95_m':residual,'xy_span_m':span.tolist()})
    if not candidates:return initial_value,info
    strongest=max(v['occupied_xy_area_m2'] for v in candidates)
    adequate=[v for v in candidates if v['occupied_xy_area_m2']>=.25*strongest]
    chosen=min(adequate,key=lambda v:v['level_world_aligned']) if floor else max(adequate,key=lambda v:v['level_world_aligned'])
    disagreement=chosen['level_world_aligned']-float(initial_value)
    replacement=(disagreement<=-.2 if floor else disagreement>=.2)
    audit={'policy':POLICY,'kind':kind,'candidate_planes':candidates,
           'spatial_boundary_candidate':chosen,'semantic_initial_fit':copy.deepcopy(initial_info),
           'chosen_minus_semantic_initial_m':float(disagreement),'replaced':replacement,
           'ground_truth_or_manual_ROI_read':False,
           'assumption':'Lowest/highest spatially substantial horizontal plane is the boundary of a single-level interior; multiple levels or reflective ghost surfaces may violate this assumption.'}
    if replacement:
        info={'supported':True,'source':'large_observed_outer_horizontal_plane_overrides_semantic_interior_surface',
            **chosen,'raw_horizontal_boundary_audit':audit}
        return chosen['level_world_aligned'],info
    info['raw_horizontal_boundary_audit']=audit
    return initial_value,info
