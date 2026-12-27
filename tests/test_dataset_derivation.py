"""CPU doubles validate orchestration and exact inputs, not physical acceptance."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_dataset_build import source
from manipulation.tasks.kestrel.core.artifacts import content_digest
from manipulation.tasks.kestrel.core.targets.build import BuildOptions, build_dataset
from manipulation.tasks.kestrel.core.targets.derive_dataset import (
    PREFIX,
    _unit_quaternions,
    assemble_dataset,
    derive_dataset_geometry,
    plan_jobs,
    resolve_dataset_rows,
    run_jobs,
)
from manipulation.tasks.kestrel.core.targets.derived_inputs import DerivedCache, read_assembled
from manipulation.tasks.kestrel.core.targets.target_set import TargetSet


@pytest.fixture
def native_case(source,tmp_path):
    data,v2,raw=source
    raw['squeeze_joint_torque_nm']=np.arange(12*22,dtype=np.float32).reshape(12,22)/100
    np.savez(data/'shard_001.npz',**raw)
    cache=DerivedCache(tmp_path/'cache')
    target=build_dataset(data,v2=v2,cache=cache,options=BuildOptions(objects=2,grasps_per_object=2))
    return data,v2,raw,cache,target


def _controls():
    return {'seed':7,'runtime_contract_sha256':'a'*64,
            'builder':{'entrypoint':'explicit/cpu_test_double.py','sha256':'b'*64},
            'settle_s':1.5,'verify_s':1.,'physics_dt_s':1/240,'spawn_clearance_m':.003,
            'drop_height_m':.15,'max_speed_m_s':.01,'max_spin_rad_s':.1,
            'minimum_accepted':64,'consumer_minimum_poses':64}


def _backend(jobs):
    return {job.member:{'controls_digest':content_digest(job.parameters),
                        'quaternion_xyzw':[[0.,0.,0.,1.] for _ in range(64)],
                        'evidence':{'backend':'explicit_cpu_test_double','attempted':70,'accepted':64,'failed':6}}
            for job in jobs}


def test_source_row_adapter_keeps_exact_measured_pose_and_same_row_torque(native_case):
    data,_,raw,_,target=native_case
    resolved=resolve_dataset_rows(target,data,require_torque=True)
    for label,row in resolved.items():
        i=row['proof']['row']
        assert row['proof']['shard']=='shard_001.npz'
        assert row['proof']['target_field']=='hand_qpos_grasp_rad'
        np.testing.assert_array_equal(row['hand_q_rad'],raw['hand_qpos_grasp_rad'][i].astype(np.float64))
        np.testing.assert_array_equal(row['squeeze_joint_torque_nm'],raw['squeeze_joint_torque_nm'][i].astype(np.float64))
        assert row['proof']['squeeze_torque_digest']==content_digest(row['squeeze_joint_torque_nm'])


@pytest.mark.parametrize('changed',['meta','shard','joints','hand','position','quaternion'])
def test_source_adapter_refuses_hash_joint_and_target_mismatches(native_case,changed):
    data,_,raw,_,target=native_case
    if changed=='meta':
        path=data/'meta.json';text=json.loads(path.read_text());text['extra']='changed';path.write_text(json.dumps(text))
    elif changed=='shard':
        raw['done'][0]=False;np.savez(data/'shard_001.npz',**raw)
    else:
        metadata=copy.deepcopy(target.metadata);arrays={key:value.copy() for key,value in target.arrays.items()}
        if changed=='joints':metadata['joint_names']=metadata['joint_names'][::-1]
        elif changed=='hand':arrays['hand_q_rad'][0,0]+=.01
        elif changed=='position':arrays['palm_position_object_m'][0,0]+=.01
        else:arrays['palm_quaternion_object_xyzw'][0]=[np.sin(.1),0,0,np.cos(.1)]
        if changed=='joints':
            with pytest.raises(ValueError,match='canonical H22 joint order'):
                TargetSet.create(metadata,arrays,asset_roots=target.asset_roots,provenance=target.header.provenance)
            # Exercise the adapter's independent guard on a damaged in-memory
            # object as well as F3's earlier native constructor guard.
            target=copy.deepcopy(target)
            target.metadata['joint_names']=metadata['joint_names']
        else:
            target=TargetSet.create(metadata,arrays,asset_roots=target.asset_roots,provenance=target.header.provenance)
    with pytest.raises(ValueError):resolve_dataset_rows(target,data,require_torque=True)


def test_batch_backend_cache_reuse_subset_and_native_assembly(native_case,tmp_path):
    data,_,_,cache,target=native_case;kind='settled_pose_bank';controls=_controls()
    jobs=plan_jobs(target,data,kind=PREFIX+kind,controls=controls)
    calls=[]
    def backend(batch):
        calls.append(tuple(job.member for job in batch))
        return _backend(batch)
    entries=run_jobs(jobs,cache=cache,backend=backend)
    assert calls==[tuple(job.member for job in jobs)]
    assert [entry.key for entry in run_jobs(jobs,cache=cache,backend=backend)]==[entry.key for entry in entries]
    assert len(calls)==1
    path=tmp_path/(kind+'.bin')
    header=assemble_dataset(target,jobs,entries,output=path)
    loaded,data_bytes=read_assembled(path,PREFIX+kind,target_set=target.digest)
    assert loaded==header and data_bytes==path.read_bytes()
    subset=target.subset((target.target_ids[-1],))
    subjobs=plan_jobs(subset,data,kind=PREFIX+kind,controls=controls)
    subentries=run_jobs(subjobs,cache=cache,backend=backend)
    assert len(calls)==1
    assert set(entry.key for entry in subentries)<=set(entry.key for entry in entries)
    subheader=assemble_dataset(subset,subjobs,subentries,output=tmp_path/'subset.bin')
    assert subheader.target_set==subset.digest
    with pytest.raises(ValueError):read_assembled(path,PREFIX+kind,target_set=subset.digest)
    with np.load(path,allow_pickle=False) as archive:
        assert json.loads(str(archive['metadata']))['counts']=={job.member:64 for job in jobs}


@pytest.mark.parametrize('bad',['wrong_controls','missing_member','wrong_counts','not_a_rotation','too_few_poses'])
def test_bad_backend_results_never_become_cache_entries(native_case,bad):
    data,_,_,cache,target=native_case
    jobs=plan_jobs(target,data,kind=PREFIX+'settled_pose_bank',controls=_controls())
    def backend(batch):
        results=_backend(batch);first=results[batch[0].member]
        if bad=='wrong_controls':first['controls_digest']='c'*64
        elif bad=='missing_member':results.pop(batch[-1].member)
        elif bad=='wrong_counts':first['evidence']['failed']+=1
        elif bad=='not_a_rotation':first['quaternion_xyzw'][0]=[2.]*4
        else:
            first['quaternion_xyzw']=first['quaternion_xyzw'][:63]
            first['evidence'].update(accepted=63,failed=7)
        return results
    with pytest.raises(ValueError):run_jobs(jobs,cache=cache,backend=backend)
    assert not (cache.root/'settled_pose_bank').exists()


def test_settled_math_accepts_one_but_native_consumer_minimum_is_enforced(native_case):
    np.testing.assert_array_equal(_unit_quaternions([[0.,0.,0.,1.]]),[[0.,0.,0.,1.]])
    data,_,_,cache,target=native_case
    controls=_controls()
    jobs=plan_jobs(target,data,kind=PREFIX+'settled_pose_bank',controls=controls)
    def backend(batch):
        results=_backend(batch)
        for result in results.values():
            result['quaternion_xyzw']=[[0.,0.,0.,1.]]
            result['evidence'].update(attempted=1,accepted=1,failed=0)
        return results
    with pytest.raises(ValueError,match='consumer minimum'):run_jobs(jobs,cache=cache,backend=backend)
    assert not (cache.root/'settled_pose_bank').exists()
    controls['minimum_accepted']=1
    with pytest.raises(ValueError,match='consumer minimum'):
        plan_jobs(target,data,kind=PREFIX+'settled_pose_bank',controls=controls)


def test_geometry_derives_through_the_same_writer_without_mutating_target(native_case,tmp_path):
    data,v2,_,_,target=native_case;before=target.digest
    output=derive_dataset_geometry(target,data,v2=v2,repository_root=tmp_path,cache=DerivedCache(tmp_path/'new_cache'))
    assert target.digest==before
    assert set(output)=={obj['object_key'] for obj in target.metadata['objects']}
    for obj in target.metadata['objects']:
        spec,entry=output[obj['object_key']]
        assert spec==obj['geometry'] and entry.kind==PREFIX+'geometry'


def test_assembly_refuses_old_jobs_for_changed_native_target_content(native_case,tmp_path):
    data,_,_,cache,target=native_case
    jobs=plan_jobs(target,data,kind=PREFIX+'settled_pose_bank',controls=_controls())
    entries=run_jobs(jobs,cache=cache,backend=_backend)
    metadata=copy.deepcopy(target.metadata);metadata['objects'][0]['mass_kg']=1.5*metadata['objects'][0]['mass_kg']
    changed=TargetSet.create(metadata,{k:v.copy() for k,v in target.arrays.items()},asset_roots=target.asset_roots,
                             provenance=target.header.provenance)
    with pytest.raises(ValueError,match='content differs'):
        assemble_dataset(changed,jobs,entries,output=tmp_path/'bad.json')
    assert not (tmp_path/'bad.json').exists()


@pytest.mark.parametrize('which',['inputs','source'])
def test_batch_backend_cannot_change_its_request_after_cache_identity_is_computed(native_case,which):
    data,_,_,cache,target=native_case
    jobs=plan_jobs(target,data,kind=PREFIX+'settled_pose_bank',controls=_controls())
    def backend(batch):
        results=_backend(batch)
        if which=='inputs':batch[0].parameters['seed']+=1
        else:batch[0].source['object']['scale']+=.1
        return results
    with pytest.raises(ValueError,match='mutated'):run_jobs(jobs,cache=cache,backend=backend)
    assert not (cache.root/'settled_pose_bank').exists()


def test_cache_tamper_and_forged_entry_cannot_be_assembled(native_case,tmp_path):
    from dataclasses import replace
    data,_,_,cache,target=native_case
    jobs=plan_jobs(target,data,kind=PREFIX+'settled_pose_bank',controls=_controls())
    entries=run_jobs(jobs,cache=cache,backend=_backend)
    bad=replace(entries[0],data=entries[0].data+b' ')
    with pytest.raises(ValueError,match='payload digest'):
        assemble_dataset(target,jobs,(bad,*entries[1:]),output=tmp_path/'bad.json')
    (entries[0].path/'payload.json').write_bytes(entries[0].data+b' ')
    with pytest.raises(ValueError,match='digest'):run_jobs(jobs,cache=cache,backend=_backend)


def test_native_artifact_cannot_overwrite_other_derived_bytes(native_case,tmp_path):
    data,_,_,cache,target=native_case
    jobs=plan_jobs(target,data,kind=PREFIX+'settled_pose_bank',controls=_controls())
    entries=run_jobs(jobs,cache=cache,backend=_backend)
    path=tmp_path/'existing.json';path.write_bytes(b'original evidence')
    with pytest.raises(FileExistsError):assemble_dataset(target,jobs,entries,output=path)
    assert path.read_bytes()==b'original evidence'


def test_command_plan_resolves_the_native_builder_and_actual_consumer(tmp_path):
    from manipulation.tasks.kestrel.core.targets.derive_dataset import backend_command_plan
    root=tmp_path/'root'
    reader=root/'manipulation/tasks/kestrel/core/mdp/settled_poses.py'
    reader.parent.mkdir(parents=True);reader.write_text('SETTLED_POSE_BANK_MIN_POSES = 64')
    tool=root/'scripts/kestrel/build_settled_bank.py'
    tool.parent.mkdir(parents=True);tool.write_text('# explicit fixture builder')
    plan=backend_command_plan(PREFIX+'settled_pose_bank',root)
    assert plan['consumer']['minimum_poses']==64
    assert plan['implementation_available'] is True and plan['physics_validation_required'] is True
    assert plan['command'][:2]==['python','scripts/kestrel/build_settled_bank.py']
    assert '--derive-request' in plan['command'] and '--derive-result' in plan['command']
    assert 'required_adapters' not in plan and 'command_limit' not in plan
