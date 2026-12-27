"""Package direction rules apply to ordinary, lazy and literal entry-point imports."""
from pathlib import Path
import ast
import re

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = 'manipulation.tasks.kestrel'
RETIRED_TASK = 'manipulation.tasks.' + '_'.join(('sin' + 'obj', 'mul' + 'gra'))
OLD = (RETIRED_TASK, 'scripts.manipulation', 'tests.manipulation')


def violations(source, module, is_package=False):
    tree = ast.parse(source)
    docs = {id(node.body[0].value) for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    references = []
    literal_json_paths = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            references.extend((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = module.split('.') if is_package else module.split('.')[:-1]
            prefix = prefix[:len(prefix) - node.level + 1] if node.level else []
            base = '.'.join([*prefix, *([node.module] if node.module else [])])
            references.append((base, node.lineno))
            references.extend((base + '.' + alias.name, node.lineno) for alias in node.names if alias.name != '*')
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            for match in re.finditer(r'(?:manipulation[./]tasks|scripts|tests)[./][A-Za-z_][\w./]*', node.value):
                reference = (match.group().replace('/', '.'), node.lineno)
                references.append(reference)
                if '/' in node.value and node.value.endswith('.json') and match.group() == node.value:
                    literal_json_paths.add(reference)
    task = PACKAGE + '.task'
    in_task = module == task or module.startswith(task + '.')
    found = []
    for target, line in references:
        if any(target == old or target.startswith(old + '.') for old in OLD):
            found.append((line, target, 'deleted namespace'))
        if ((target, line) not in literal_json_paths and (target == task or target.startswith(task + '.'))
                and (module == PACKAGE or module.startswith(PACKAGE + '.')) and not in_task
                and module != PACKAGE + '.registry'):
            found.append((line, target, 'the shared code depends on the task'))
    return found


def test_production_dependency_direction_and_old_namespace_absence():
    roots = (ROOT / PACKAGE.replace('.', '/'), ROOT / 'scripts/kestrel', ROOT / 'train')
    assert all(root.is_dir() for root in roots)
    failures = []
    for root in roots:
        for path in sorted(root.rglob('*.py')):
            module = path.relative_to(ROOT).with_suffix('').as_posix().replace('/', '.')
            package = module.endswith('.__init__')
            module = module.removesuffix('.__init__')
            failures.extend((str(path.relative_to(ROOT)), *row) for row in violations(path.read_text(), module, package))
    assert failures == []


def test_isolation_checks_lazy_relative_imports_and_literal_entry_points():
    assert violations('def f():\n    from ..task import Bad\n', PACKAGE + '.core.a')
    assert violations(f'TARGET = "{RETIRED_TASK}:Old"\n', PACKAGE + '.core.a')
    assert violations(f'TARGET = "{PACKAGE}.task.runner:Runner"\n', PACKAGE + '.core.a')
    assert violations(f'from {RETIRED_TASK} import env_cfg\n', 'scripts.kestrel.contact.check')
    assert violations('from . import task\n', PACKAGE, is_package=True)


def test_registry_and_task_references_are_allowed():
    assert not violations('from . import task\n', PACKAGE + '.registry')
    assert not violations('from .rewards import Reward\n', PACKAGE + '.task.env_cfg')
    assert not violations(f'"""Historical {RETIRED_TASK} reference."""\n', PACKAGE + '.core.a')
    assert not violations(f'from {PACKAGE}.task import reset\n', 'train.train')


def test_json_source_paths_are_not_python_entry_points_but_keep_namespace_checks():
    stage = PACKAGE + '.task'
    geometry = stage.replace('.', '/') + '/data/geometry.json'
    assert not violations(f'SOURCE_INPUT = {geometry!r}\n', PACKAGE + '.core.targets.derive_backend')
    retired = RETIRED_TASK.replace('.', '/') + '/data/geometry.json'
    assert violations(f'SOURCE_INPUT = {retired!r}\n', PACKAGE + '.core.targets.derive_backend')
    python_source = stage.replace('.', '/') + '/reset.py'
    assert violations(f'ENTRY = {python_source!r}\n', PACKAGE + '.core.targets.derive_backend')
    assert violations(f'ENTRY = "{stage}.reset:EventsCfg"\n', PACKAGE + '.core.targets.derive_backend')
