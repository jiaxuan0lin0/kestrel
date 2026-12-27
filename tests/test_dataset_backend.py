"""Real native storage/protocol checks; process executors here are CPU doubles."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_dataset_build import source
from tests.test_dataset_derivation import native_case, _controls, _backend
from manipulation.tasks.kestrel.core.targets.derive_backend import (
    NativeToolBackend, TOOL_PATHS, bind_controls, implementation_contract, read_request, write_results,
)
from manipulation.tasks.kestrel.core.targets.derive_dataset import PREFIX, plan_jobs, run_jobs, assemble_dataset
from manipulation.tasks.kestrel.core.targets.derive_settled import accepted_measurement


@pytest.fixture
def tool_case(native_case,tmp_path):
    data,_,_,cache,target=native_case
    target=target.write(tmp_path/'target')
    native=tmp_path/'native';overlay=tmp_path/'overlay'
    path=native/'manipulation/tasks/kestrel/core/physics.py'
    path.parent.mkdir(parents=True);path.write_text('DEFAULT_DT = 1 / 240\n')
    for tool in TOOL_PATHS.values():
        path=overlay/tool;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# explicit CPU process fixture\n')
    controls=bind_controls(PREFIX+'settled_pose_bank',_controls(),
                           source_root=native,overlay_root=overlay)
    jobs=plan_jobs(target,data,kind=PREFIX+'settled_pose_bank',controls=controls)
    return data,cache,target,native,overlay,jobs


def test_backend_batches_missing_members_and_cache_reuses_without_a_process(tool_case,tmp_path):
    data,cache,target,native,overlay,jobs=tool_case
    calls=[]
    def execute(command,**kwargs):
        calls.append((command,kwargs))
        request_path=command[command.index('--derive-request')+1]
        output=command[command.index('--derive-result')+1]
        request,actual_target,actual_jobs=read_request(request_path,source_root=native,overlay_root=overlay,
                                                     kind=PREFIX+'settled_pose_bank')
        assert actual_target.digest==target.digest
        assert [job.member for job in actual_jobs]==[job.member for job in jobs]
        write_results(output,request,actual_jobs,_backend(actual_jobs))
    backend=NativeToolBackend(target_set=target,dataset=data,source_root=native,overlay_root=overlay,
                             work=tmp_path/'work',device='cpu',execute=execute)
    entries=run_jobs(jobs,cache=cache,backend=backend)
    assert len(calls)==1
    command,kwargs=calls[0]
    assert command[1]==str(overlay/TOOL_PATHS['settled_pose_bank'])
    assert kwargs['check'] is True and kwargs['cwd']==native
    assert command[-3:]==['--headless','--device','cpu']
    assert [entry.key for entry in run_jobs(jobs,cache=cache,backend=backend)]==[entry.key for entry in entries]
    assert len(calls)==1
    output=tmp_path/'bank.npz'
    assemble_dataset(target,jobs,entries,output=output)
    with np.load(output) as archive:assert len(archive.files)==len(jobs)+1


def test_backend_runs_a_limited_number_of_members_at_a_time(tool_case,tmp_path):
    data,cache,target,native,overlay,jobs=tool_case
    calls=[]
    def execute(command,**kwargs):
        request,_,part=read_request(command[command.index('--derive-request')+1],source_root=native,overlay_root=overlay,
                                    kind=PREFIX+'settled_pose_bank')
        calls.append(([job.member for job in part],request['num_envs']))
        write_results(command[command.index('--derive-result')+1],request,part,_backend(part))
    backend=NativeToolBackend(target_set=target,dataset=data,source_root=native,overlay_root=overlay,work=tmp_path/'work',
                              device='cpu',num_envs=32*len(jobs),members_per_run=1,execute=execute)
    assert len(jobs)>1 and len(run_jobs(jobs,cache=cache,backend=backend))==len(jobs)
    assert calls==[([job.member],32) for job in jobs]


@pytest.mark.parametrize('change',['runtime_code','tool_code','source_shard','request_target','request_member','request_source','request_digest'])
def test_backend_refuses_changed_implementation_source_or_request_before_execution(tool_case,tmp_path,change):
    data,cache,target,native,overlay,jobs=tool_case
    calls=[]
    backend=NativeToolBackend(target_set=target,dataset=data,source_root=native,overlay_root=overlay,
                             work=tmp_path/'work',device='cpu',execute=lambda *a,**kw:calls.append(a))
    if change=='runtime_code':
        (native/'manipulation/tasks/kestrel/core/physics.py').write_text('DEFAULT_DT = 1 / 120\n')
    elif change=='tool_code':
        (overlay/TOOL_PATHS['settled_pose_bank']).write_text('# changed implementation\n')
    elif change=='source_shard':
        (data/'shard_001.npz').write_bytes(b'changed source')
    else:
        from dataclasses import asdict
        from manipulation.tasks.kestrel.core.artifacts import content_digest
        records=[asdict(job) for job in jobs]
        request={'schema':'native_dataset_derive_request','version':1,'kind':PREFIX+'settled_pose_bank',
            'target_set':str(target.path),'target_digest':target.digest,'dataset':str(data),
            'jobs':records,'jobs_digest':content_digest(records),'num_envs':64}
        if change=='request_target':request['target_digest']='0'*64
        elif change=='request_member':request['jobs'][0]['inputs']['object']['scale']+=.1
        elif change=='request_source':request['jobs'][0]['source']['object']['scale']+=.1
        else:request['jobs_digest']='0'*64
        path=tmp_path/'request.json';path.write_text(json.dumps(request))
        with pytest.raises(ValueError):
            read_request(path,source_root=native,overlay_root=overlay,kind=PREFIX+'settled_pose_bank')
        assert calls==[]
        return
    with pytest.raises(ValueError):backend(jobs)
    assert calls==[]


@pytest.mark.parametrize('change',['wrong_digest','wrong_target','missing','duplicate'])
def test_backend_refuses_wrong_or_incomplete_process_results(tool_case,tmp_path,change):
    data,_,target,native,overlay,jobs=tool_case
    def execute(command,**kwargs):
        request,_,actual=read_request(command[command.index('--derive-request')+1],source_root=native,
            overlay_root=overlay,kind=PREFIX+'settled_pose_bank')
        path=Path(command[command.index('--derive-result')+1])
        write_results(path,request,actual,_backend(actual))
        doc=json.loads(path.read_text())
        if change=='wrong_digest':doc['jobs_digest']='0'*64
        elif change=='wrong_target':doc['target_digest']='0'*64
        elif change=='missing':doc['results'].pop()
        else:doc['results'][-1]=doc['results'][0]
        path.write_text(json.dumps(doc))
    backend=NativeToolBackend(target_set=target,dataset=data,source_root=native,overlay_root=overlay,
                             work=tmp_path/'work',device='cpu',execute=execute)
    with pytest.raises(ValueError):backend(jobs)


def _settled_controls():
    return dict(_controls(),max_attempts_per_object=256,max_verify_shift_m=.003,
                max_verify_rotation_rad=.02,max_bottom_gap_m=.005,max_penetration_m=.001)


@pytest.mark.parametrize('field,value',[('max_speed_m_s',.011),('max_spin_rad_s',.11),
    ('verify_shift_m',.004),('verify_rotation_rad',.021),('bottom_gap_m',.006),
    ('bottom_gap_m',-.0011),('table_margin_m',-.001),('max_speed_m_s',float('nan')),
    ('quaternion_xyzw',[0,0,0,2])])
def test_settled_measured_acceptance_rejects_instability_fallthrough_and_bad_rotation(field,value):
    controls=_settled_controls()
    row={'quaternion_xyzw':[0.,0.,0.,1.],'max_speed_m_s':.005,'max_spin_rad_s':.01,
         'verify_shift_m':.001,'verify_rotation_rad':.01,'bottom_gap_m':.0001,'table_margin_m':.1}
    assert accepted_measurement(row,controls)
    row[field]=value
    assert not accepted_measurement(row,controls)


def test_implementation_digest_is_location_independent_but_tracks_adapter_helpers(tool_case,tmp_path):
    _,_,_,native,overlay,_=tool_case
    import shutil
    n=tmp_path/'native_copy';o=tmp_path/'overlay_copy'
    shutil.copytree(native,n);shutil.copytree(overlay,o)
    before=implementation_contract(native,overlay)
    assert implementation_contract(n,o)==before
    helper=o/'manipulation/tasks/kestrel/core/targets/helper.py'
    helper.parent.mkdir(parents=True);helper.write_text('VALUE = 3\n')
    assert implementation_contract(n,o)['sha256']!=before['sha256']
    asset=n/'assets/robots/h22_wave/model.urdf'
    asset.parent.mkdir(parents=True);asset.write_text('<robot name="first"/>')
    first=implementation_contract(n,o)['sha256']
    asset.write_text('<robot name="changed"/>')
    assert implementation_contract(n,o)['sha256']!=first


def test_native_settled_assembly_rechecks_each_measured_acceptance(native_case,tmp_path):
    from manipulation.tasks.kestrel.core.artifacts import content_digest
    data,_,_,cache,target=native_case
    controls=_settled_controls()
    jobs=plan_jobs(target,data,kind=PREFIX+'settled_pose_bank',controls=controls)
    row={'quaternion_xyzw':[0.,0.,0.,1.],'max_speed_m_s':.005,'max_spin_rad_s':.01,
         'verify_shift_m':.001,'verify_rotation_rad':.01,'bottom_gap_m':.0001,'table_margin_m':.1,
         'accepted':True}
    def backend(batch):
        return {job.member:{'controls_digest':content_digest(controls),
            'evidence':{'backend':'native_physx_random_drop_and_reset_verify','attempted':64,'accepted':64,'failed':0},
            'quaternion_xyzw':[[0.,0.,0.,1.]]*64,
            'measurements':[dict(row,attempt=i) for i in range(64)]} for job in batch}
    entries=run_jobs(jobs,cache=cache,backend=backend)
    output=tmp_path/'native_measured_bank.npz'
    assemble_dataset(target,jobs,entries,output=output)
    with np.load(output) as archive:
        assert archive['metadata'].shape==()
        assert json.loads(str(archive['metadata']))['schema']=='settled_object_pose_bank'
    def bad_backend(batch):
        results=backend(batch)
        results[batch[0].member]['measurements'][3]['bottom_gap_m']=.1
        return results
    from manipulation.tasks.kestrel.core.targets.derived_inputs import DerivedCache
    with pytest.raises(ValueError,match='actual measurements'):
        run_jobs(jobs,cache=DerivedCache(tmp_path/'badcache'),backend=bad_backend)


def test_g3_cli_build_and_plan_use_actual_native_target_storage(source,tmp_path,capsys,monkeypatch):
    from manipulation.tasks.kestrel.core.targets.derive_cli import main
    from manipulation.tasks.kestrel.core.targets.target_set import load
    data,v2,raw=source
    raw['squeeze_joint_torque_nm']=np.arange(12*22,dtype=np.float32).reshape(12,22)/100
    np.savez(data/'shard_001.npz',**raw)
    assert main(['build','--dataset',str(data),'--v2',str(v2),
        '--objects','2','--grasps-per-object','2','--name','cli_native','--output-root',str(tmp_path/'sets'),
        '--cache-root',str(tmp_path/'cache')])==0
    result=json.loads(capsys.readouterr().out)
    target=load(result['path'])
    assert len(target.target_ids)==4 and result['digest']==target.digest
    native=tmp_path/'native';overlay=tmp_path/'overlay'
    implementation=native/'manipulation/tasks/kestrel/core/config.py'
    implementation.parent.mkdir(parents=True);implementation.write_text('DT = 1 / 240')
    tool=overlay/TOOL_PATHS['settled_pose_bank'];tool.parent.mkdir(parents=True);tool.write_text('# fixture tool')
    controls=tmp_path/'controls.json';controls.write_text(json.dumps(_controls()))
    import manipulation.tasks.kestrel.core.targets.derive_cli as cli
    native_tool=native/TOOL_PATHS['settled_pose_bank'];native_tool.parent.mkdir(parents=True);native_tool.write_bytes(tool.read_bytes())
    monkeypatch.setattr(cli,'PROJECT_ROOT',native)
    assert main(['derive','--target-set',str(target.path),'--dataset',str(data),'--kind','settled_pose_bank',
        '--controls',str(controls),
        '--cache-root',str(tmp_path/'cache'),'--output',str(tmp_path/'bank.npz'),'--work',str(tmp_path/'work'),
        '--plan-only'])==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['execute'] is False and plan['target_set']==target.digest
    assert [row['member'] for row in plan['components']]==[obj['object_key'] for obj in target.metadata['objects']]
    assert not (tmp_path/'bank.npz').exists()
