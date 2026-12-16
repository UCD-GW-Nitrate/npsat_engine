#!/usr/bin/env python3
"""Analytic GHB/Neumann regression tests on one through four MPI ranks."""
import argparse, os, re, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flow_baseline import summarize
from shared_flow_tests import parse_ranks

BUDGET = re.compile(r'BUDGET Recharge=(\S+) Neumann=(\S+) GHB=(\S+) Dirichlet=(\S+).* Imbalance=(\S+) Relative=(\S+)')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--ranks', type=parse_ranks, default=parse_ranks('1-4'))
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[1]
    source = repo/'examples/boundary_flow'
    dest = Path(a.output).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    exe = str(Path(a.exe).resolve())
    env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT='1', OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1')
    references = {}

    def run(name, fixture, ranks, error=None, remove=None):
        folder = dest/name
        shutil.copytree(str(source/'input'), str(folder/'input'))
        (folder/'output').mkdir()
        text = (source/fixture).read_text().replace('Main = examples/boundary_flow', 'Main = '+str(folder))
        if remove:
            (folder/'input'/remove).unlink()
        cfg = folder/'case.ini'; cfg.write_text(text)
        command = ['mpirun','-np',str(ranks),exe,'-c',str(cfg),'--print-config']
        cp = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True, timeout=90)
        (folder/'run.log').write_text(cp.stdout)
        if error:
            assert cp.returncode != 0 and error in cp.stdout, (name, cp.returncode, error)
            assert not list((folder/'output').glob('*.vtu'))
            return
        assert cp.returncode == 0, name+' failed; see '+str(folder/'run.log')
        match = BUDGET.search(cp.stdout); assert match, name+' missing budget'
        budget = [float(x) for x in match.groups()]
        assert abs(budget[4]) < 2e-8, (name,budget)
        assert max(abs(x) for x in budget[:4]) < 1e-8 or budget[5] < 2e-8, (name,budget)
        data = summarize(folder/'output')
        if fixture == 'ghb_top_moving.ini':
            budgets = [[float(x) for x in m] for m in BUDGET.findall(cp.stdout)]
            assert len(budgets) == 3, (name, budgets)
            for values in budgets:
                assert abs(values[4]) < 2e-8 and values[5] < 2e-8, (name, values)
            for filename, arrays in data.items():
                step = int(re.search(r'ghbmoving(\d{3})', filename).group(1))
                xyz = arrays['Points/0']; head = arrays['PointData/Head']
                gradient = budgets[step][2] / 10000.0
                assert all(abs(h - (10.0 + gradient*xyz[3*i+2])) < 4e-6
                           for i,h in enumerate(head)), (name, filename)
            signature = tuple(x for values in budgets for x in values[:5])
            if fixture in references:
                assert max(abs(x-y) for x,y in zip(signature,references[fixture])) < 4e-6, name
            else:
                references[fixture] = signature
            return

        points = []; heads = []
        for arrays in data.values():
            xyz = arrays['Points/0']; h = arrays['PointData/Head']
            points.extend(zip(xyz[0::3], xyz[1::3], xyz[2::3])); heads.extend(h)
        if fixture == 'ghb_top.ini':
            expected = lambda x,y,z: 10.0 + (2.0/7.0)*z
            assert abs(budget[2]-20000.0/7.0) < 2e-8
        elif fixture == 'ghb_stress1.ini':
            expected = lambda x,y,z: 20.0 - 3.0*z/7.0
            assert abs(budget[2]+60000.0/7.0) < 2e-8
        elif fixture in ('ghb_zero.ini','ghb_equal.ini'):
            expected = lambda x,y,z: 10.0
            assert abs(budget[2]) < 2e-9
        elif fixture == 'neumann_bottom.ini':
            expected = lambda x,y,z: 10.0 + .001*(12.0-z)
            assert abs(budget[1]-10.0) < 2e-9
        else:
            expected = lambda x,y,z: 10.0 + .001*x
            assert abs(budget[1]-1.2) < 2e-9
        assert max(abs(h-expected(*q)) for q,h in zip(points,heads)) < 4e-6, name
        signature = (min(heads),max(heads),budget[1],budget[2],budget[3])
        key = fixture
        if key in references:
            assert max(abs(x-y) for x,y in zip(signature,references[key])) < 4e-6, name
        else:
            references[key] = signature

    valid = ['ghb_top.ini','ghb_stress1.ini','ghb_zero.ini','ghb_equal.ini','ghb_top_moving.ini','neumann_bottom.ini','neumann_lateral.ini']
    for ranks in a.ranks:
        for fixture in valid:
            run(fixture[:-4]+'-mpi'+str(ranks), fixture, ranks)
    rank = max(a.ranks)
    run('invalid-top-neumann','invalid_top_neumann.ini',rank,'TOP Neumann is not supported')
    run('invalid-overlap','invalid_overlap.ini',rank,'overlaps another boundary condition')
    run('invalid-conductance','invalid_conductance.ini',rank,'conductance must be finite and nonnegative')
    run('missing-ghb','ghb_top.ini',rank,'Cannot open file',remove='ghb_top.dat')
    print('boundary flow tests passed:', len(valid)*len(a.ranks)+4)

if __name__ == '__main__':
    main()
