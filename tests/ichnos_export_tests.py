#!/usr/bin/env python3
"""Verify the exact v2 binary protocol, physical velocities and MPI exports."""
import argparse
import configparser
import math
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path
from shared_flow_tests import parse_ranks


def unpack(stream, fmt):
    fmt = "<" + fmt
    return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))


def cell_id(stream):
    length, = unpack(stream, "I")
    text = stream.read(length)
    assert len(text) == length
    return text.decode("ascii")


def read_velocity(path, rank, ranks, points, mode):
    with path.open("rb") as stream:
        magic, version, dim, r, n, p, m, cells, count = unpack(stream,"8s6I2Q")
        assert magic == b"NPSIVL1\0" and (version,dim,r,n,p,m)==(1,3,rank,ranks,points,mode)
        assert count==cells*points
        records=[]
        for _ in range(count):
            values=unpack(stream,"6dI2d")
            assert values[6]==rank and all(math.isfinite(x) for x in values)
            records.append((values,cell_id(stream)))
        assert stream.read()==b""
    return cells, records


def read_graph(path, rank, ranks):
    with path.open("rb") as stream:
        magic, version, dim, r, n, cells=unpack(stream,"8s4IQ")
        assert magic==b"NPSIGR1\0" and (version,dim,r,n)==(1,3,rank,ranks)
        records={}
        for _ in range(cells):
            x,y,z,count=unpack(stream,"3dI")
            cid=cell_id(stream)
            neighbors=[cell_id(stream) for _ in range(count)]
            assert neighbors==sorted(set(neighbors)) and cid not in neighbors
            assert cid not in records
            records[cid]=((x,y,z),neighbors)
        assert stream.read()==b""
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--ranks",type=parse_ranks,default=parse_ranks("1-4"))
    parser.add_argument("--v2",help="Optional actual v2 executable for header/graph/velocity comparison")
    parser.add_argument("--redist",help="Optional actual Redist executable")
    parser.add_argument("--ichnos-probe",help="Optional probe compiled against actual Ichnos headers")
    args=parser.parse_args()
    dest=Path(args.output).resolve(); dest.mkdir(parents=True,exist_ok=False)
    exe=str(Path(args.exe).resolve())
    repo=Path(__file__).resolve().parents[1]
    fixture=repo/"examples/shared_flow"

    def prepare(name, ranks, options=None, refined=False, moving=False, sources=False):
        folder=dest/(name+"-mpi"+str(ranks))
        shutil.copytree(fixture/"input",folder/"input")
        (folder/"output").mkdir()
        cfg=configparser.ConfigParser(); cfg.optionxform=str
        cfg.read(fixture/("moving.ini" if moving else "sources.ini" if sources else "fixed.ini"))
        cfg["Paths"]["Main"]=str(folder)
        cfg["Output"].update({"Prefix":"track","Print_vtk":"0","Save_ichnos_data":"1",
            "Ichnos_format":"both","Ichnos_points_per_cell":"1",
            "Ichnos_write_graph":"1","Velocity_write_batch_size":"1",
            "Ichnos_write_max_attempts":"2","Ichnos_write_retry_delay_seconds":"0"})
        if options: cfg["Output"].update({key:str(value) for key,value in options.items()})
        if sources:
            # All four cells in this one-layer fixture have the original
            # exporter's order-two volume samples. Use its unscaled output
            # as a reference for the nonuniform head gradients.
            cfg["FEM"]["PrintVelocityFieldCloud"]="1"
            cfg["FEM"]["VelocityMultiplier"]="1"
        if refined:
            cfg["Discretization"]["Nxyz"]="2,2,2"
            cfg["Discretization"]["Vertical"]="0,0.5,1"
            cfg["Refinement"]["Top"]="1"
            cfg["Refinement"]["TopDepth"]="0"
        with (folder/"case.ini").open("w") as out: cfg.write(out)
        return folder,["mpirun","-np",str(ranks),exe,"-c",str(folder/"case.ini")]

    def run(folder, command, error=None):
        completed=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 universal_newlines=True,timeout=90)
        (folder/"run.log").write_text(completed.stdout)
        if error:
            assert completed.returncode!=0 and error in completed.stdout, completed.stdout
        else:
            assert completed.returncode==0, (folder,completed.stdout)
        return completed.stdout

    def inspect(folder,ranks,points,mode,fmt="both",graph=True,analytic=True,expected_cells=None,
                simple_graph=False):
        files=folder/"output"
        all_graph={}; all_ids=set(); all_points=[]; n_cells=0
        for rank in range(ranks):
            base=files/("track_4redist_"+str(rank).zfill(4))
            vel=Path(str(base)+".vel.bin"); gra=Path(str(base)+".grph.bin")
            va=Path(str(base)+".vel"); ga=Path(str(base)+".grph")
            if fmt in ("binary","both"):
                cells, records=read_velocity(vel,rank,ranks,points,mode)
                assert (gra.exists())==graph
                graphs=read_graph(gra,rank,ranks) if graph else {}
                if fmt=="both":
                    ascii_records=[]
                    for line in va.read_text().splitlines():
                        fields=line.split()
                        ascii_records.append((tuple(float(x) for x in fields[:-1]),fields[-1]))
                    assert records==ascii_records
                    if graph:
                        ascii_graph={}
                        for line in ga.read_text().splitlines():
                            fields=line.split(); assert int(fields[3])==len(fields)-5
                            ascii_graph[fields[4]]=(tuple(float(x) for x in fields[:3]),fields[5:])
                        assert graphs==ascii_graph
                else:
                    assert not va.exists() and not ga.exists()
            else:
                assert not vel.exists() and not gra.exists()
                records=[]
                for line in va.read_text().splitlines():
                    fields=line.split()
                    records.append((tuple(float(x) for x in fields[:-1]),fields[-1]))
                cells=len(records)//points
                graphs={}
                assert ga.exists()==graph
                if graph:
                    for line in ga.read_text().splitlines():
                        fields=line.split()
                        assert int(fields[3])==len(fields)-5
                        graphs[fields[4]]=(tuple(float(x) for x in fields[:3]),fields[5:])
            assert len(records)==cells*points
            ids={cid for _,cid in records}
            assert len(ids)==cells and not all_ids.intersection(ids)
            all_ids.update(ids); n_cells+=cells
            if graph:
                assert ids==set(graphs)
                all_graph.update(graphs)
            for values,cid in records:
                assert values[6]==rank and values[7]>0 and values[8]>0
                assert all(math.isfinite(x) for x in values)
                if analytic:
                    assert max(abs(values[3]),abs(values[4]),abs(values[5]+0.001))<1e-8, values
                all_points.append(values)
        if expected_cells is not None: assert n_cells==expected_cells
        if graph:
            for cid,(_,neighbors) in all_graph.items():
                assert set(neighbors)<=all_ids
                assert all(cid in all_graph[other][1] for other in neighbors)
                if simple_graph: assert len(neighbors)==n_cells-1
        assert not list(files.glob("*.part"))
        return n_cells, len(all_points)

    def reference_v2(folder,ranks,points):
        if not args.v2: return
        reference=folder/"reference"
        shutil.copytree(folder/"input",reference/"input")
        (reference/"output").mkdir()
        cfg=configparser.ConfigParser(); cfg.optionxform=str
        cfg.read(fixture/"v2.ini")
        # v2 requires an explicit Kz master even when Kz equals Kxy.
        cfg["Properties"]["Kz"]=cfg["Properties"]["Kxy"]
        cfg["Paths"]["Main"]=str(reference)
        cfg["Output"].update({"Prefix":"track","Print_vtk":"0","Save_ichnos_data":"1",
                              "Ichnos_format":"binary","Ichnos_points_per_cell":str(points),
                              "Ichnos_face_mode":"fine","Velocity_write_batch_size":"1",
                              "Ichnos_write_max_attempts":"2","Ichnos_write_retry_delay_seconds":"0"})
        with (reference/"case.ini").open("w") as out: cfg.write(out)
        run(reference,["mpirun","-np",str(ranks),args.v2,"-c",str(reference/"case.ini")])
        inspect(reference,ranks,points,0,"binary",expected_cells=4,simple_graph=True)
        # Compare actual header bytes and graph records for the same grid.
        # The velocity payloads use the same physical units and sampling
        # locations; FEM and HMFEM roundoff can differ.
        for rank in range(ranks):
            base="track_4redist_"+str(rank).zfill(4)
            v1=folder/"output"/(base+".vel.bin")
            v2=reference/"output"/(base+".vel.bin")
            assert v1.read_bytes()[:48]==v2.read_bytes()[:48]
            assert (folder/"output"/(base+".grph.bin")).read_bytes()==(reference/"output"/(base+".grph.bin")).read_bytes()
            _,a=read_velocity(v1,rank,ranks,points,0)
            _,b=read_velocity(v2,rank,ranks,points,0)
            assert len(a)==len(b)
            for (av,aid),(bv,bid) in zip(a,b):
                assert aid==bid
                assert max(abs(x-y) for x,y in zip(av,bv))<1e-8, (av,bv)

    def downstream(folder,ranks,points):
        if not args.redist: return
        output=folder/"output"
        # Redistribute every source rank into one encompassing polygon.
        # This allows checking the real consumers independent of partitioning.
        domain=folder/"domain.dat"
        domain.write_text("1\n0 4\n-1 -1\n101 -1\n101 101\n-1 101\n")
        config=folder/"redist.conf"
        config.write_text(f"{ranks} {output/'track_4redist_'} 4 .vel.bin 1 1 binary binary 1 2 0\n"
                          f"6 6 1 2 3 4 5 6\n16 16 16 0 16 16\n{domain} {domain}\n{output/'redistributed_'}\n")
        result=subprocess.run(["mpirun","-np","1",args.redist,str(config)],
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True,timeout=90)
        (folder/"redist.log").write_text(result.stdout)
        assert result.returncode==0, result.stdout
        vel=output/"redistributed_0000.vel.bin"; gra=output/"redistributed_0000.grph.bin"
        assert vel.exists() and gra.exists()
        with vel.open("rb") as stream:
            magic,version,dim,rank,nproc,ndata,count=unpack(stream,"8s5IQ")
            assert magic==b"RDIVEL1\0" and count==4*points and ndata==6
        if args.ichnos_probe:
            result=subprocess.run([args.ichnos_probe,str(vel),str(gra),"0"],stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,universal_newlines=True,timeout=90)
            (folder/"ichnos.log").write_text(result.stdout)
            assert result.returncode==0 and f"ICHNOS_READER_OK {4*points}" in result.stdout, result.stdout

    for rank in args.ranks:
        folder,cmd=prepare("both",rank)
        run(folder,cmd); inspect(folder,rank,1,0,expected_cells=4,simple_graph=True)
        downstream(folder,rank,1)
        reference_v2(folder,rank,1)
        folder,cmd=prepare("eight",rank,{"Ichnos_points_per_cell":8,"Velocity_write_batch_size":2})
        run(folder,cmd); inspect(folder,rank,8,0,expected_cells=4,simple_graph=True)
        downstream(folder,rank,8)
        reference_v2(folder,rank,8)
        for points in (1,8):
            folder,cmd=prepare("refined-"+str(points),rank,{"Ichnos_format":"binary",
                                         "Ichnos_points_per_cell":points},refined=True)
            run(folder,cmd); inspect(folder,rank,points,0,"binary",expected_cells=36)
        folder,cmd=prepare("moving",rank,moving=True)
        log=run(folder,cmd); inspect(folder,rank,1,0,expected_cells=4)
        assert log.count("MESH_SOLVE cells=4")==3
        folder,cmd=prepare("ascii-no-graph",rank,{"Ichnos_format":"ascii","Ichnos_write_graph":0})
        run(folder,cmd); inspect(folder,rank,1,0,"ascii",False,expected_cells=4)
        folder,cmd=prepare("binary-no-graph",rank,{"Ichnos_format":"BINARY","Ichnos_write_graph":0})
        run(folder,cmd); inspect(folder,rank,1,0,"binary",False,expected_cells=4)
        folder,cmd=prepare("sources",rank,{"Ichnos_points_per_cell":8},sources=True)
        log=run(folder,cmd); inspect(folder,rank,8,0,analytic=False,expected_cells=4)
        transverse_variation=False
        for source_rank in range(rank):
            out=folder/"output"
            suffix=str(source_rank).zfill(4)
            _,records=read_velocity(out/("track_4redist_"+suffix+".vel.bin"),
                                    source_rank,rank,8,0)
            legacy=[tuple(map(float,line.split()[:6])) for line in
                    (out/("track_"+suffix+".vel")).read_text().splitlines() if line.strip()]
            for values,cid in records:
                matches=[row for row in legacy
                         if max(abs(a-b) for a,b in zip(row[:3],values[:3]))<=0.0051]
                assert len(matches)==1, (values,matches)
                assert max(abs(a-b) for a,b in zip(matches[0][3:6],values[3:6]))<=5.1e-7
                # On this rectangular mesh, RT0 would have vx depending
                # only on x. A transverse change demonstrates this test
                # exercises a gradient that the former RT0 field discarded.
                for other,other_id in records:
                    if cid==other_id and abs(values[0]-other[0])<1e-9:
                        if abs(values[3]-other[3])>1e-7:
                            transverse_variation=True
        assert transverse_variation, "Source case must exercise non-RT0 gradients"

        assert log.count("QWELLS:")==1 and log.count("Q_streams =")==1,log
        budget=re.search(r"BUDGET .*?Wells=(\S+) Streams=(\S+) Imbalance=(\S+)",log)
        assert budget and abs(float(budget[1])+0.25)<1e-9 and abs(float(budget[2])-.32)<1e-9
        assert abs(float(budget[3]))<1e-8

    rank=max(args.ranks)
    for name,key,value in [("bad-format","Ichnos_format","other"),("bad-points","Ichnos_points_per_cell",2),
                           ("bad-mode","Ichnos_face_mode","other"),("bad-batch","Velocity_write_batch_size",0),
                           ("bad-attempts","Ichnos_write_max_attempts",0)]:
        folder,cmd=prepare(name,rank,{key:value})
        run(folder,cmd,error=key)
    # Force one rank's publish to fail persistently. Collective retries
    # must stop at the configured maximum, without a rank-dependent hang.
    folder,cmd=prepare("permanent-failure",rank,{"Ichnos_format":"binary"})
    (folder/"output"/"track_4redist_0000.vel.bin").mkdir()
    run(folder,cmd,error="failed after 2 attempts")
    assert not list((folder/"output").glob("*.part"))

    folder,cmd=prepare("temporary-obstruction",rank,{"Ichnos_format":"binary"})
    temporary=folder/"output"/"track_4redist_0000.vel.bin.part"
    temporary.mkdir()
    run(folder,cmd,error="failed after 2 attempts")
    assert temporary.is_dir()

    # A transient filesystem obstruction is removed during the retry delay.
    # This exercises actual collective rewriting, not a mock success.
    folder,cmd=prepare("transient-failure",rank,{"Ichnos_format":"binary",
                                                 "Ichnos_write_retry_delay_seconds":2})
    obstruction=folder/"output"/"track_4redist_0000.vel.bin"; obstruction.mkdir()
    with (folder/"run.log").open("w") as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+60
            while "before rewriting" not in (folder/"run.log").read_text():
                assert proc.poll() is None and time.monotonic()<deadline
                time.sleep(.05)
            obstruction.rmdir()
            assert proc.wait(timeout=90)==0
        finally:
            if proc.poll() is None: proc.kill(); proc.wait()
    inspect(folder,rank,1,0,"binary",expected_cells=4)
    assert "after 2 attempt(s)" in (folder/"run.log").read_text()

    print("Ichnos export tests passed on ranks",args.ranks,
          "with downstream readers" if args.redist else "")


if __name__=="__main__":
    main()
