"""Read-only CLI registry. Never import or execute the inspected sources."""
import ast
import math
import re
from pathlib import Path
TOOLS = Path(__file__).resolve().parent

def tree(name):
    return ast.parse((TOOLS / name).read_text(encoding='utf-8'))

def constant(module, key):
    return ast.literal_eval(next((n.value for n in module.body if isinstance(n, (ast.Assign, ast.AnnAssign)) and getattr(n.targets[0] if isinstance(n, ast.Assign) else n.target, 'id', None) == key)))

def field(name, **kw):
    optional = name.startswith('-')
    key = name.lstrip('-')
    nargs = kw.get('nargs')
    if kw.get('action') not in (None, 'store_true'):
        raise ValueError(kw)
    result = dict(key=key, option=name if optional else '', type='flag' if kw.get('action') else kw.get('type', 'str'), required=kw.get('required', not optional and nargs not in ('?', '*')), many=nargs in ('+', '*'))
    result.update({k: v for k, v in kw.items() if k in ('help', 'choices', 'default', 'nargs')})
    if key == 'colab-bin':
        result['choices'] = ['colab']
    if key == 'session':
        result['pattern'] = '^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$'
    return result

def discover():
    """Read parser definitions without running plugins, device code or CLI entry points."""
    registry = {}
    plugins = sorted((p.name for p in (TOOLS.parent / 'plugins').iterdir() if (p / (p.name + '.cpp')).is_file()))
    for group, file in constant(tree('paw.py'), 'GROUPS').items():
        mod = tree(file)
        # samples is the only group with a manual sys.argv dispatcher.
        if group == 'samples':
            verbs = {n.comparators[0].value for n in ast.walk(mod) if isinstance(n, ast.Compare) and getattr(n.left, 'id', '') == 'cmd'}
            if verbs != {'list', 'check', 'pack', 'restore'}:
                raise ValueError(verbs)
            for verb in sorted(verbs):
                fields = [] if verb == 'list' else [field('name', choices=sorted(constant(mod, 'SETS')))]
                if verb in ('pack', 'restore'):
                    fields.append(field('archive', type='Path'))
                registry[group + '.' + verb] = fields
            continue
        special = {'names': plugins, 'names()': plugins, "ROOT / 'work/downloads'": 'work/downloads'}
        if group == 'sources':
            comp = next((n for n in ast.walk(mod) if isinstance(n, ast.DictComp) and ast.unparse(n.key) == 'name'))
            special['sorted(LOCKS)'] = sorted([*ast.literal_eval(comp.generators[0].iter), *(n.slice.value for n in ast.walk(mod) if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and (ast.unparse(n.value) == 'LOCKS'))])
        if group == 'project':
            special['TRACK_KINDS'] = constant(mod, 'TRACK_KINDS')
        if group == 'midi':
            special['sorted(INSTRUMENT_RANGES)'] = sorted(constant(mod, 'INSTRUMENT_RANGES'))
        if group == 'daw':
            special['vst_host.MODES'] = constant(tree('vst_host.py'), 'MODES')
        common = []
        commands = {}
        targets = {}
        helpers = {}

        def scan(body, env):
            for n in body:
                if isinstance(n, ast.FunctionDef):
                    if n.name in ('build_parser', 'main'):
                        scan(n.body, env)
                    elif n.name == 'add_lock_flags':
                        helpers[n.name] = n.body
                if isinstance(n, ast.If) and '__name__' in ast.unparse(n.test):
                    scan(n.body, env)
                if isinstance(n, ast.For) and any((isinstance(c, ast.Attribute) and c.attr == 'add_parser' for c in ast.walk(n))):
                    for v in ast.literal_eval(n.iter):
                        scan(n.body, {**env, n.target.id: v})
                if not isinstance(n, (ast.Assign, ast.Expr)) or not isinstance(n.value, ast.Call):
                    continue
                call = n.value
                if getattr(call.func, 'id', '') in helpers:
                    scan(helpers[call.func.id], env)
                if not isinstance(call.func, ast.Attribute):
                    continue
                op = call.func.attr
                if op == 'ArgumentParser':
                    targets[n.targets[0].id] = common
                if op == 'add_parser':
                    a = call.args[0]
                    name = env[a.id] if isinstance(a, ast.Name) else ast.literal_eval(a)
                    commands[name] = []
                    if isinstance(n, ast.Assign):
                        targets[n.targets[0].id] = commands[name]
                if op == 'add_argument':
                    kw = {}
                    for k in call.keywords:
                        s = ast.unparse(k.value)
                        kw[k.arg] = s if k.arg == 'type' else special[s] if s in special else ast.literal_eval(k.value)
                    targets[call.func.value.id].append(field(ast.literal_eval(call.args[-1]), **kw))
        scan(mod.body, {})
        if commands:
            for cmd, fields in commands.items():
                registry[group + '.' + cmd] = [dict(f, parent=True) for f in common] + fields
        elif common and common[0]['key'] == 'action':
            for cmd in common[0]['choices']:
                registry[group + '.' + cmd] = common[1:]
        elif common:
            registry[group] = common
        else:
            raise ValueError(group)
    return registry

def compile_args(reg, op, values):
    """Build positional and optional arguments for a fixed entry point, without shell parsing."""
    if op not in reg or not isinstance(values, dict) or set(values) - {f['key'] for f in reg[op]}:
        raise ValueError(op)
    group, _, verb = op.partition('.')
    before = [group]
    after = [verb] if verb else []
    for f in reg[op]:
        k = f['key']
        if k not in values:
            if f['required']:
                raise ValueError(k)
            continue
        target = before if f.get('parent') else after
        v = values[k]
        if f['type'] == 'flag':
            if type(v) != bool:
                raise ValueError(k)
            if v:
                target.append(f['option'])
            continue
        items = v if f['many'] else [v]
        if not isinstance(items, list) or (not items and f['required']):
            raise ValueError(k)
        if f['many'] and f['option']:
            target.append(f['option'])
        for x in items:
            if type(x) not in {'int': (int,), 'float': (float, int)}.get(f['type'], (str,)):
                raise ValueError(k)
            if isinstance(x, float) and (not math.isfinite(x)):
                raise ValueError(k)
            if 'choices' in f and x not in f['choices']:
                raise ValueError(k)
            if 'pattern' in f and (not re.fullmatch(f['pattern'], x)):
                raise ValueError(k)
            if isinstance(x, str) and (not x or '\x00' in x or x.startswith('-')):
                raise ValueError(k)
            target.append((f['option'] + '=' if f['option'] and (not f['many']) else '') + str(x))
    return before + after

def connector(reg):
    result = {}
    for op, fields in reg.items():
        props = {}
        for f in fields:
            item = {'type': {'int': 'integer', 'float': 'number', 'flag': 'boolean'}.get(f['type'], 'string')}
            if 'choices' in f:
                item['enum'] = f['choices']
            if 'pattern' in f:
                item['pattern'] = f['pattern']
            if f['many']:
                item = dict(type='array', items=item, minItems=int(f['required']))
            if 'help' in f:
                item['description'] = f['help']
            if 'default' in f and f['default'] is not None:
                item['default'] = f['default']
            if f['key'] == 'token':
                item['writeOnly'] = True
            props[f['key']] = item
        result[op] = dict(type='object', properties=props, required=[f['key'] for f in fields if f['required']], additionalProperties=False)
    return result
