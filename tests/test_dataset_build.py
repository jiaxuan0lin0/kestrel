import copy
import json
import shutil
from pathlib import Path
import numpy as np
import pytest
from manipulation.h22_hand import H22_JOINT_NAMES

from manipulation.tasks.kestrel.core.targets.build import BuildOptions, TARGET_FIELD, build_dataset, farthest_grasps, nested_objects
from manipulation.tasks.kestrel.core.targets.build_geometry import collision_pieces, derive_geometry
from manipulation.tasks.kestrel.core.targets.derived_inputs import DerivedCache
from manipulation.tasks.kestrel.core.targets.target_set import load, sha256_file


def _authored_mass(root,names,scales):
    """An authored-mass dataset double: per (object, scale) a USD file and its manifest row."""
    rows=[]
    for name in names:
        for scale in scales:
            relative=f'usd/s{scale:.2f}/{name}.usd';path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text('#usda 1.0\n')
            mass=450*2.0e-4*scale**3
            rows.append({'object_name':str(name),'scale':float(np.float32(scale)),'usd':relative,'sha256':sha256_file(path),
                         'mass_kg':mass,'center_of_mass_m':[.001,0.,.002],
                         'inertia_kg_m2':(mass*1e-4*np.array([[2.,.1,0.],[.1,3.,0.],[0.,0.,4.]])).tolist()})
    (root/'manifest.json').write_text(json.dumps({'pairs':rows}))


@pytest.fixture
def source(tmp_path,monkeypatch):
    data=tmp_path/'data';v2=tmp_path/'v2';data.mkdir();(v2/'geometry').mkdir(parents=True);(v2/'usd').mkdir()
    import manipulation.tasks.kestrel.core.targets.build as builder
    _authored_mass(tmp_path/'v3_mass',['alpha','bravo','charlie'],(.11,.08))
    monkeypatch.setattr(builder,'DEFAULT_AUTHORED_MASS_DATASET',tmp_path/'v3_mass')
    names=np.array(['alpha','bravo','charlie']);joints=list(H22_JOINT_NAMES)
    (data/'meta.json').write_text(json.dumps({'schema_version':2,'training_target_field':TARGET_FIELD,'joint_names':joints,'sources':{'upstream_revision':'fixture1'}}))
    scales=np.array([.11,.08]);mask=np.ones((3,2),dtype=bool)
    np.savez(v2/'objects.npz',object_name=names,scales=scales,excluded=np.zeros(3,dtype=bool),train_scale=mask,in_dataset=mask,visual_volume_m3=np.full(3,2.0e-4))
    q=np.zeros((3,2,2,4),dtype=np.float32);q[...,3]=1
    usable=np.ones((3,2,2),dtype=bool);usable[:,0,0]=False
    heights=np.full((3,2,2),.03,dtype=np.float32);heights[:,:,0]=.025
    # The authored-mass dataset's rest table (lenient rule; its pinned default the first usable mode here).
    np.savez(tmp_path/'v3_mass'/'rest_poses.npz',object_name=names[::-1],scales=scales,usable=usable,v2_usable=usable,default_rest_index=np.argmax(usable,-1),
             start_quat_xyzw=q,start_height_m=heights,top_height_m=np.full((3,2,2),.06,dtype=np.float32),spawn_clearance_m=np.array(0.,dtype=np.float32))
    vertices=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=np.float64)
    cloud=np.tile(vertices,(512,1)).astype(np.float32)
    for name in names:
        (v2/'usd'/f'{name}.usd').write_text('#usda 1.0\n')
        np.savez(v2/'geometry'/f'{name}.npz',piece_points=vertices,piece_sizes=np.array([4],dtype=np.int32),untouched=np.array([13,29],dtype=np.int16))
    index=np.repeat(np.arange(3,dtype=np.int16),4)
    pos=np.zeros((12,3),dtype=np.float32);pos[:,0]=np.tile([0,.01,.02,.03],3)
    quat=np.zeros((12,4),dtype=np.float32);quat[:,3]=1
    hand=np.zeros((12,22),dtype=np.float32);hand[:,0]=np.arange(12,dtype=np.float32)/20
    arrays=dict(object_name=names,object_index=index,obj_scale=np.full(12,.11,dtype=np.float32),done=np.ones(12,dtype=bool),
                joint_names=np.array(joints),points=np.stack([cloud]*3),palm_position_object_m=pos,palm_quaternion_object_xyzw=quat,
                hand_qpos_grasp_rad=hand,hand_qpos_pregrasp_rad=hand+1,palm_shift_mm=np.linspace(0,2,12,dtype=np.float32))
    np.savez(data/'shard_001.npz',**arrays)
    return data,v2,arrays


def test_nested_rank_is_independent_of_input_order_and_prefix_stable():
    keys=[('a',.11),('b',.11),('c',.08),('d',.11)]
    full=nested_objects(keys,4,42)
    assert nested_objects(keys[::-1],2,42)==full[:2]
    assert nested_objects(keys,3,42)==full[:3]
    assert set(nested_objects(keys,4,7))==set(keys)
    with pytest.raises(ValueError):nested_objects(keys,5,42)


def test_fps_preserves_source_values_and_quaternion_sign_invariance():
    p=np.array([[0,0,0],[1,0,0],[2,0,0],[3,0,0]],dtype=np.float32)
    q=np.tile([0,0,0,1.],(4,1));hand=np.zeros((4,22));labels=np.array([100,2,300,4],dtype=np.int64)
    before=(p.copy(),q.copy(),hand.copy())
    options=BuildOptions(position_weight=1,orientation_weight=0,joint_weight=0)
    chosen=farthest_grasps(p,q,hand,labels,4,object_scale=1,options=options)
    # On a line the second pick must be the farther endpoint from the first.
    assert chosen[1] in (0,3)
    assert abs(p[chosen[1],0]-p[chosen[0],0])==max(abs(p[:,0]-p[chosen[0],0]))
    for count in (1,2,3):
        assert np.array_equal(farthest_grasps(p,q,hand,labels,count,object_scale=1,options=options),chosen[:count])
    signed=q.copy();signed[::2]*=-1
    assert np.array_equal(chosen,farthest_grasps(p,signed,hand,labels,4,object_scale=1,options=options))
    for a,b in zip((p,q,hand),before,strict=True):assert np.array_equal(a,b)


def test_fps_zero_distance_ties_use_source_label_order():
    labels=np.array([70,10,40,20],dtype=np.int64);p=np.zeros((4,3));q=np.tile([0,0,0,1.],(4,1));hand=np.zeros((4,22))
    chosen=farthest_grasps(p,q,hand,labels,4,object_scale=.11,options=BuildOptions())
    assert labels[chosen[1:]].tolist()==sorted(set(labels.tolist())-{int(labels[chosen[0]])})


@pytest.mark.parametrize('bad', [BuildOptions(objects=True),BuildOptions(seed=-1),BuildOptions(scales=()),BuildOptions(position_weight=-1),BuildOptions(position_weight=0,orientation_weight=0,joint_weight=0)])
def test_invalid_selection_parameters_reject(bad):
    with pytest.raises(ValueError):bad.validate()


def test_build_uses_same_merged_rows_and_v2_identity_not_table_position(source,tmp_path):
    data,v2,raw=source;cache=DerivedCache(tmp_path/'cache');options=BuildOptions(objects=3,grasps_per_object=2)
    result=build_dataset(data,v2=v2,cache=cache,options=options)
    assert len(result.target_ids)==6 and len(result.metadata['objects'])==3
    assert result.arrays['target_slot'].tolist()==list(range(6))
    # Every target rests on its object's pinned default rest pose (TargetSet schema 4: the target's own).
    assert (result.arrays['rest_height_m']==float(np.float32(.03))).all() and 'rest_height_m' not in result.metadata['objects'][0]
    for obj in result.metadata['objects']:
        assert obj['scene_profile']['usable_rest_indices']==[1]
        assert obj['volume_m3']==2.0e-4*.11**3
        assert obj['scene_profile']['binding']=='dataset_registry'
        # The (object, scale) authored-mass USD and its manifest's mass properties.
        name=obj['scene_profile']['source_object_name']
        assert obj['usd']['root']=='v3_mass' and obj['usd']['path']==f'usd/s0.11/{name}.usd'
        assert obj['mass_kg']==450*2.0e-4*.11**3 and obj['center_of_mass_m']==[.001,0.,.002]
        assert result.resolve_asset(result.metadata['objects'].index(obj),'usd')==tmp_path/'v3_mass'/obj['usd']['path']
    for i,label in enumerate(result.target_ids):
        row=(label & ((1<<32)-1))-1
        assert label>>32==1
        np.testing.assert_array_equal(result.arrays['hand_q_rad'][i],raw[TARGET_FIELD][row].astype(np.float64))
        np.testing.assert_array_equal(result.arrays['palm_position_object_m'][i],raw['palm_position_object_m'][row].astype(np.float64))
        assert not np.array_equal(result.arrays['hand_q_rad'][i],raw['hand_qpos_pregrasp_rad'][row])
    path=tmp_path/'set';result.write(path);assert load(path).digest==result.digest


def test_identical_inputs_relocate_without_changing_identity_and_subset_reuses_geometry(source,tmp_path):
    data,v2,_=source;options=BuildOptions(objects=2,grasps_per_object=2)
    first=build_dataset(data,v2=v2,cache=DerivedCache(tmp_path/'cache1'),options=options)
    relocated=tmp_path/'relocated';shutil.copytree(data,relocated/'data');shutil.copytree(v2,relocated/'v2')
    second=build_dataset(relocated/'data',v2=relocated/'v2',cache=DerivedCache(tmp_path/'cache2'),options=options)
    assert first.digest==second.digest
    before={str(p):sha256_file(p) for p in (tmp_path/'cache1').rglob('*') if p.is_file()}
    subset=first.subset((first.target_ids[-1],first.target_ids[0]))
    assert subset.metadata['parent_digest']==first.digest
    for obj in subset.metadata['objects']:
        assert obj['geometry'] in [o['geometry'] for o in first.metadata['objects']]
    assert before=={str(p):sha256_file(p) for p in (tmp_path/'cache1').rglob('*') if p.is_file()}


def test_more_objects_retains_the_ranked_prefix_and_each_selected_grasp(source,tmp_path):
    data,v2,_=source;cache=DerivedCache(tmp_path/'cache')
    small=build_dataset(data,v2=v2,cache=cache,options=BuildOptions(objects=1,grasps_per_object=2))
    large=build_dataset(data,v2=v2,cache=cache,options=BuildOptions(objects=3,grasps_per_object=2))
    assert small.metadata['objects']==large.metadata['objects'][:1]
    for key in small.arrays:np.testing.assert_array_equal(small.arrays[key],large.arrays[key][:2])


@pytest.mark.parametrize('change',['old_field','joint_order','nonfinite'])
def test_wrong_fields_joint_order_and_bad_selected_values_reject(source,tmp_path,change):
    data,v2,arrays=source;arrays=copy.deepcopy(arrays)
    if change=='old_field':arrays['hand_qpos_rad']=arrays.pop(TARGET_FIELD)
    elif change=='joint_order':arrays['joint_names']=arrays['joint_names'][::-1]
    else:arrays[TARGET_FIELD][:]=np.nan
    np.savez(data/'shard_001.npz',**arrays)
    with pytest.raises(ValueError):build_dataset(data,v2=v2,cache=DerivedCache(tmp_path/'cache'),options=BuildOptions(objects=1))


def test_collision_writer_exact_scale_cast_and_cache_preserves_other_arrays(source,tmp_path):
    _,v2,_=source;path=v2/'geometry/alpha.npz';before=sha256_file(path)
    with np.load(path,allow_pickle=False) as d:raw={k:d[k] for k in d.files}
    pieces,sizes=collision_pieces(raw,.11)
    assert pieces.dtype==np.float32 and sizes.dtype==np.int32
    np.testing.assert_array_equal(pieces,(raw['piece_points'].astype(np.float64)*.11).astype(np.float32))
    cloud=np.tile(raw['piece_points'],(512,1)).astype(np.float32);cache=DerivedCache(tmp_path/'cache')
    spec,entry=derive_geometry(path,.11,cloud,cache=cache)
    with np.load(entry.path/'payload.npz',allow_pickle=False) as result:
        np.testing.assert_array_equal(result['untouched'],raw['untouched'])
        np.testing.assert_array_equal(result['piece_points_m'],pieces)
        assert result['surface_points_m'].shape==(2048,3)
    again,same=derive_geometry(path,.11,cloud,cache=cache)
    assert spec==again and same.key==entry.key and sha256_file(path)==before
    broken={**raw,'piece_sizes':np.array([3],dtype=np.int32)}
    with pytest.raises(ValueError):collision_pieces(broken,.11)


def test_cube_piece_is_the_exact_eight_corner_box():
    corners=np.array([[x,y,z] for x in (-.03,.03) for y in (-.03,.03) for z in (-.03,.03)])
    points,sizes=collision_pieces({},1,cube_hull=corners)
    np.testing.assert_array_equal(points,corners.astype(np.float32));assert sizes.tolist()==[8]


def test_v2_lookup_uses_names_and_float32_scale_identity_with_distinct_values(source,tmp_path):
    data,v2,_=source
    with np.load(v2/'objects.npz') as d:objects={k:d[k] for k in d.files}
    with np.load(tmp_path/'v3_mass'/'rest_poses.npz') as d:rest={k:d[k] for k in d.files}
    objects['visual_volume_m3'][:]=[.21,.32,.43]
    rest['scales']=rest['scales'].astype(np.float32)
    for j,name in enumerate(rest['object_name']):
        rest['start_height_m'][j,0,1]={'alpha':.021,'bravo':.032,'charlie':.043}[str(name)]
    np.savez(v2/'objects.npz',**objects);np.savez(tmp_path/'v3_mass'/'rest_poses.npz',**rest)
    result=build_dataset(data,v2=v2,cache=DerivedCache(tmp_path/'cache'),options=BuildOptions(objects=3))
    for slot,obj in enumerate(result.metadata['objects']):
        name=obj['scene_profile']['source_object_name']
        assert obj['volume_m3']=={'alpha':.21,'bravo':.32,'charlie':.43}[name]*.11**3
        heights=result.arrays['rest_height_m'][result.arrays['object_slot']==slot]
        assert len(heights) and (heights==float(np.float32({'alpha':.021,'bravo':.032,'charlie':.043}[name]))).all()


@pytest.mark.parametrize('blocked',['excluded','train_scale','rest_usable','volume'])
def test_v2_eligibility_is_enforced_per_name_and_scale(source,tmp_path,blocked):
    data,v2,_=source
    with np.load(v2/'objects.npz') as d:objects={k:d[k] for k in d.files}
    with np.load(tmp_path/'v3_mass'/'rest_poses.npz') as d:rest={k:d[k] for k in d.files}
    if blocked=='excluded':objects['excluded'][0]=True
    elif blocked=='train_scale':objects[blocked][0,0]=False
    elif blocked=='rest_usable':
        rest['usable'][np.flatnonzero(rest['object_name']=='alpha')[0],0,:]=False
    else:objects['visual_volume_m3'][0]=4.0e-4
    np.savez(v2/'objects.npz',**objects);np.savez(tmp_path/'v3_mass'/'rest_poses.npz',**rest)
    result=build_dataset(data,v2=v2,cache=DerivedCache(tmp_path/'cache'),
                         options=BuildOptions(objects=2,max_volume_m3=3.0e-4*.11**3))
    assert {obj['scene_profile']['source_object_name'] for obj in result.metadata['objects']}=={'bravo','charlie'}


def test_fps_matches_independent_pairwise_metric_with_all_three_components():
    import hashlib
    import math
    rng=np.random.default_rng(19)
    pos=rng.normal(size=(9,3))*.06
    angles=np.linspace(-1.4,1.2,9);quat=np.stack((np.zeros(9),np.sin(angles/2),np.zeros(9),np.cos(angles/2)),axis=1)
    hand=rng.normal(size=(9,22))*.3
    labels=np.array([31,7,80,4,22,12,41,2,17],dtype=np.int64)
    options=BuildOptions(seed=5,position_weight=.7,orientation_weight=1.3,joint_weight=.4)
    distances=np.zeros((9,9))
    for i in range(9):
        for j in range(9):
            translation=sum(((float(pos[i,k])-float(pos[j,k]))/.06)**2 for k in range(3))
            rotation=(2*math.acos(min(1.,abs(sum(float(quat[i,k])*float(quat[j,k]) for k in range(4))))))**2
            fingers=sum((float(hand[i,k])-float(hand[j,k]))**2 for k in range(22))/22
            distances[i,j]=.7*translation+1.3*rotation+.4*fingers
    first=min(range(9),key=lambda i:(hashlib.sha256(json.dumps([5,int(labels[i])],separators=(',',':')).encode()).digest(),int(labels[i])))
    expected=[first]
    while len(expected)<9:
        remaining=sorted(set(range(9))-set(expected),key=lambda i:int(labels[i]))
        expected.append(max(remaining,key=lambda i:min(distances[i,j] for j in expected)))
    actual=farthest_grasps(pos,quat,hand,labels,9,object_scale=.06,options=options)
    assert actual.tolist()==expected
    perm=np.array([4,2,7,1,0,6,3,8,5])
    reordered=farthest_grasps(pos[perm],quat[perm],hand[perm],labels[perm],9,object_scale=.06,options=options)
    np.testing.assert_array_equal(labels[actual],labels[perm][reordered])


@pytest.fixture
def cube_source(source,tmp_path):
    data,v2,_=source;repo=tmp_path/'repo';assets=repo/'assets/objects/dex_cube';assets.mkdir(parents=True)
    vertices=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)],dtype=np.float32)
    cloud=np.tile(vertices,(256,1))
    hull=(vertices.astype(np.float64)*.06).astype(np.float32)
    physical=(cloud.astype(np.float64)*.06).astype(np.float32)
    (assets/'dex_cube_6cm.usda').write_text("""#usda 1.0
float physics:mass = 0.0972
double size = 0.06
""")
    np.savez(assets/'dex_cube_6cm.npz',hull_points_m=hull,surface_points_m=np.roll(physical,1,axis=0),
             scale=np.array(1.),object_name=np.array('dex_cube'),unchanged=np.array([29,31]))
    unit=np.float32(2**-.5)
    rest=np.full((1,13,4),np.nan,dtype=np.float32)
    rest[0,:6]=[[0,0,0,1],[unit,0,0,unit],[-unit,0,0,unit],[1,0,0,0],[0,unit,0,unit],[0,-unit,0,unit]]
    height=np.full((1,13),np.nan,dtype=np.float32);height[0,:6]=.5
    pos=np.arange(12,dtype=np.float32).reshape(4,3)/100
    q=np.tile(np.array([0,0,0,1],dtype=np.float32),(4,1))
    hand=np.arange(88,dtype=np.float32).reshape(4,22)/100
    raw=dict(object_name=np.array(['dex_cube']),object_index=np.zeros(4,dtype=np.int16),obj_scale=np.full(4,.06,dtype=np.float32),
             done=np.ones(4,dtype=bool),joint_names=np.array(json.loads((data/'meta.json').read_text())['joint_names']),
             points=cloud[None],rest_quat_xyzw=rest,rest_height=height,object_volume_m3=np.array([1.]),
             palm_position_object_m=pos,palm_quaternion_object_xyzw=q,hand_qpos_grasp_rad=hand,
             hand_qpos_pregrasp_rad=hand+1,palm_shift_mm=np.zeros(4,dtype=np.float32))
    np.savez(data/'shard_064.npz',**raw)
    return data,v2,repo,raw


def test_dexcube_uses_source_rows_six_rests_single_cloud_scale_and_volume(cube_source,tmp_path,monkeypatch):
    import manipulation.tasks.kestrel.core.targets.build as builder
    data,v2,repo,raw=cube_source
    geometry=repo/'assets/objects/dex_cube/dex_cube_6cm.npz';usd=geometry.with_suffix('.usda')
    before=(sha256_file(geometry),sha256_file(usd),sha256_file(data/'shard_064.npz'))
    seen=[];fps=builder.farthest_grasps
    def measured(*args,**kwargs):
        seen.append(kwargs['object_scale'])
        return fps(*args,**kwargs)
    monkeypatch.setattr(builder,'farthest_grasps',measured)
    result=build_dataset(data,v2=v2,repository_root=repo,cache=DerivedCache(tmp_path/'cache'),
                         options=BuildOptions(objects=1,grasps_per_object=4,scales=(.06,)))
    assert seen==[.06]
    obj=result.metadata['objects'][0];profile=obj['scene_profile']
    assert obj['object_key']=='dex_cube__s0.06'
    assert obj['scale']==1.0 and obj['volume_m3']==float(raw['object_volume_m3'][0])*.06**3
    assert 'mass_props' not in profile
    # The 6 cm cube at 450 kg/m^3: 0.0972 kg, centred, m a^2 / 6 about each axis.
    assert obj['mass_kg']==pytest.approx(.0972,rel=1e-12) and obj['center_of_mass_m']==[0.,0.,0.]
    np.testing.assert_allclose(obj['inertia_kg_m2'],.0972*.06**2/6*np.eye(3),rtol=1e-12,atol=0)
    assert profile['dataset_scale']==.06 and profile['dataset_scale_token']==float(np.float32(.06))
    assert obj['spawn_clearance_m']==0.
    rows=result.arrays['object_slot']==obj['slot']
    assert (result.arrays['rest_height_m'][rows]==.03).all() and (result.arrays['top_height_m'][rows]==.06).all()
    assert profile['usable_rest_indices']==list(range(6))
    np.testing.assert_array_equal(profile['usable_rest_quaternions_xyzw'],raw['rest_quat_xyzw'][0,:6].astype(np.float64))
    np.testing.assert_array_equal(profile['usable_rest_heights_m'],raw['rest_height'][0,:6].astype(np.float64)*.06)
    assert result.resolve_asset(0,'usd')==usd
    with np.load(result.resolve_asset(0,'geometry')) as derived, np.load(geometry) as original:
        np.testing.assert_array_equal(derived['surface_points_m'],(raw['points'][0].astype(np.float64)*.06).astype(np.float32))
        assert not np.array_equal(derived['surface_points_m'],original['surface_points_m'])
        np.testing.assert_array_equal(derived['hull_points_m'],original['hull_points_m'].astype(np.float64))
        np.testing.assert_array_equal(derived['piece_points_m'],original['hull_points_m'].astype(np.float32))
        assert derived['piece_sizes'].dtype==np.int32 and derived['piece_sizes'].tolist()==[8]
        np.testing.assert_array_equal(derived['unchanged'],original['unchanged'])
        np.testing.assert_array_equal(derived['surface_points_m'].min(axis=0),np.full(3,-.03,dtype=np.float32))
        np.testing.assert_array_equal(derived['surface_points_m'].max(axis=0),np.full(3,.03,dtype=np.float32))
    for i,label in enumerate(result.target_ids):
        assert label>>32==64
        row=(label & ((1<<32)-1))-1
        for target,source_key in [('hand_q_rad',TARGET_FIELD),('palm_position_object_m','palm_position_object_m'),('palm_quaternion_object_xyzw','palm_quaternion_object_xyzw')]:
            np.testing.assert_array_equal(result.arrays[target][i],raw[source_key][row].astype(np.float64))
    assert before==(sha256_file(geometry),sha256_file(usd),sha256_file(data/'shard_064.npz'))


def test_dexcube_relocation_and_prefix_keep_content_identity(cube_source,tmp_path):
    data,v2,repo,_=cube_source;options=BuildOptions(objects=1,grasps_per_object=2,scales=(.06,))
    first=build_dataset(data,v2=v2,repository_root=repo,cache=DerivedCache(tmp_path/'c1'),options=options)
    for name,path in [('data',data),('v2',v2),('repo',repo)]:shutil.copytree(path,tmp_path/'moved'/name)
    moved=tmp_path/'moved'
    second=build_dataset(moved/'data',v2=moved/'v2',repository_root=moved/'repo',cache=DerivedCache(tmp_path/'c2'),options=options)
    assert first.digest==second.digest
    full=build_dataset(data,v2=v2,repository_root=repo,cache=DerivedCache(tmp_path/'c1'),
                       options=BuildOptions(objects=1,grasps_per_object=4,scales=(.06,)))
    for key in first.arrays:np.testing.assert_array_equal(first.arrays[key],full.arrays[key][:2])
    assert load(first.write(tmp_path/'saved').path).digest==first.digest


@pytest.mark.parametrize('change',['scale','volume','five_rests','duplicate_face','scaled_cloud','small_hull'])
def test_dexcube_rejects_inconsistent_sources(cube_source,tmp_path,change):
    data,v2,repo,raw=cube_source;raw=copy.deepcopy(raw)
    if change=='scale':raw['obj_scale'][:]=.11
    elif change=='volume':raw['object_volume_m3'][0]=np.nan
    elif change=='five_rests':raw['rest_quat_xyzw'][0,5]=np.nan
    elif change=='duplicate_face':raw['rest_quat_xyzw'][0,5]=raw['rest_quat_xyzw'][0,4]
    elif change=='scaled_cloud':raw['points']*=.06
    else:
        path=repo/'assets/objects/dex_cube/dex_cube_6cm.npz'
        with np.load(path) as d:geometry={k:d[k] for k in d.files}
        geometry['hull_points_m']*=.06;np.savez(path,**geometry)
    np.savez(data/'shard_064.npz',**raw)
    with pytest.raises(ValueError):
        build_dataset(data,v2=v2,repository_root=repo,cache=DerivedCache(tmp_path/'cache'),
                      options=BuildOptions(objects=1,scales=(.06,)))


def test_dexcube_requires_requested_scale_and_obeys_volume_filter(cube_source,tmp_path):
    data,v2,repo,_=cube_source
    regular=build_dataset(data,v2=v2,repository_root=repo,cache=DerivedCache(tmp_path/'cache'),
                          options=BuildOptions(objects=3))
    assert all(obj['scene_profile']['source_object_name']!='dex_cube' for obj in regular.metadata['objects'])
    with pytest.raises(ValueError,match='only 0 available'):
        build_dataset(data,v2=v2,repository_root=repo,cache=DerivedCache(tmp_path/'cache'),
                      options=BuildOptions(objects=1,scales=(.06,),max_volume_m3=.05**3))
    with pytest.raises(ValueError,match='float32 dataset identities'):
        BuildOptions(scales=(.06,float(np.float32(.06)))).validate()
