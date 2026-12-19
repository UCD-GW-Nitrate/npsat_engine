#!/usr/bin/env python3
"""Exercise initial refinement, inspection output and elevation-only solves."""
import argparse
import configparser
import re
import shutil
import subprocess
from pathlib import Path
from flow_baseline import summarize
from shared_flow_tests import parse_ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ranks", type=parse_ranks, default=parse_ranks("1-4"))
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())
    dest = Path(args.output).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    reference = {}

    def run(name, ranks, fixture="ghb_top.ini", updates=None, error=None):
        folder = dest / (name+"-mpi"+str(ranks))
        shutil.copytree(repo/"examples/boundary_flow/input", folder/"input")
        (folder/"output").mkdir()
        cfg = configparser.ConfigParser()
        cfg.optionxform = str
        cfg.read(repo/"examples/boundary_flow"/fixture)
        cfg["Paths"]["Main"] = str(folder)
        # Four initial layers make TopDepth and partial well screens observable.
        cfg["Discretization"]["Nxyz"] = "2,2,4"
        cfg["Discretization"]["Vertical"] = "0,0.25,0.5,0.75,1"
        # One simple quadrilateral for FILE extrusion testing.
        (folder/"input"/"quad.dat").write_text("4 1\n0 0\n100 0\n0 100\n100 100\n0 1 2 3\n")
        cfg["Output"]["Prefix"] = name
        cfg["Output"]["Print_initial_mesh"] = "0"
        cfg["Output"]["Print_mesh_exit"] = "1"
        cfg["Output"]["Print_mesh_with_prop"] = "1"
        if name == "defaults":
            cfg.remove_section("Refinement")
        for section, entries in (updates or {}).items():
            for key, value in entries.items():
                cfg[section][key] = str(value)
        with (folder/"case.ini").open("w") as out:
            cfg.write(out)
        result = subprocess.run(["mpirun","-np",str(ranks),exe,"-c",str(folder/"case.ini")],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                universal_newlines=True, timeout=120)
        (folder/"run.log").write_text(result.stdout)
        if error:
            assert result.returncode != 0 and error in result.stdout, (name,result.stdout)
            return
        assert result.returncode == 0, (name,folder/"run.log")
        cells = int(re.search(r"INITIAL_MESH cells=(\d+)",result.stdout).group(1))
        if name in reference:
            assert cells == reference[name], (name,ranks,cells,reference[name])
        else:
            reference[name] = cells
        if cfg["Output"]["Print_mesh_exit"] == "1":
            assert "Solving system" not in result.stdout and "MESH_SOLVE" not in result.stdout
        if cfg["Output"]["Print_mesh_with_prop"] == "1":
            assert (folder/"output"/(name+"_mesh_properties.pvtu")).is_file()
            arrays = summarize(folder/"output")
            arrays = [d for f,d in arrays.items() if "_mesh_properties" in f]
            assert arrays
            fields = lambda key: [v for a in arrays for v in a["PointData/"+key]]
            assert all(abs(v-1)<1e-8 for v in fields("kx"))
            assert all(abs(v-0.3)<1e-6 for v in fields("porosity"))
            assert max(fields("is_dirichlet_boundary")) == 1
            if name == "properties":
                assert all(abs(v-0.3)<1e-6 for v in fields("sy"))
                assert all(abs(v-0.001)<1e-8 for v in fields("ss"))
                assert all(abs(v-0.001)<1e-8 for v in fields("kz"))
                assert max(fields("is_recharge_boundary")) == 1
                assert abs(max(fields("recharge"))-0.002)<1e-8
            if fixture == "ghb_top.ini":
                assert max(fields("ghb_head")) == 14 and max(fields("ghb_conductance")) == .5
            if fixture == "neumann_bottom.ini":
                assert max(fields("is_neumann_boundary")) == 1
                assert abs(max(fields("neumann_flux"))-.001)<1e-8
        return cells, folder, result.stdout

    for rank in args.ranks:
        assert run("base",rank)[0] == 16
        assert run("defaults",rank)[0] > 128
        assert run("properties",rank,updates={
            "Properties":{"Sy":"porosity.master","Ss":"flux.master","Kz":"flux.master"},
            "Sources":{"Rch_Data":"recharge.master","Rch_factor":2},
            "Tracing":{"EnableParticleTracking":1}})[0] == 16
        assert run("global",rank,updates={"Refinement":{"Initial":1}})[0] == 128
        shallow=run("top",rank,updates={"Refinement":{"Top":1,"TopDepth":0}})[0]
        deep=run("top-depth",rank,updates={"Refinement":{"Top":1,"TopDepth":1}})[0]
        assert shallow==44 and deep==72, (rank,shallow,deep)
        assert run("repeated-top",rank,updates={"Refinement":{"Top":2,"TopDepth":2}})[0]>deep
        cells, folder, _ = run("file-slices",rank,updates={
            "Geometry":{"Type":"FILE","MeshFileName":"quad.dat"},
            "Discretization":{"Vertical":"0,0.1,0.3,0.8,1"}})
        assert cells==4
        z = {round(v,5) for arrays in summarize(folder/"output").values()
             for v in arrays["Points/0"][2::3]}
        assert z == {0.0,1.2,3.6,9.6,12.0}, z
        cells, folder, _ = run("box-slices",rank,updates={
            "Discretization":{"Vertical":"0,0.1,0.3,0.8,1"}})
        assert cells==16
        z = {round(v,5) for arrays in summarize(folder/"output").values()
             for v in arrays["Points/0"][2::3]}
        assert z == {0.0,1.2,3.6,9.6,12.0}, z
        assert run("dirichlet",rank,updates={"Refinement":{"Dirichlet":1}})[0]==44
        assert run("ghb",rank,updates={"Refinement":{"GHB":1}})[0]==44
        assert run("neumann",rank,"neumann_bottom.ini",{"Refinement":{"Neumann":1}})[0]==44
        sources={"Well_Data":"wells.csv","Well_Rates":"well_rates.dat"}
        assert run("wells",rank,updates={"Sources":sources,"Refinement":{"Wells":1},"FEM":{"WellModel":"mnw"}})[0]>16
        assert run("well-threshold",rank,updates={"Sources":sources,
                   "Refinement":{"Wells":1,"WellMinScreenLength":100,"WellMinScreenCellFraction":2}})[0]==16
        assert run("streams",rank,updates={"Sources":{"Stream_Data":"streams.dat","Stream_Rates":"stream_rates.dat"},
                   "Refinement":{"Streams":1}})[0]>16
        cells, folder, log = run("moving",rank,"ghb_top_moving.ini",{
            "Refinement":{"Top":1,"TopDepth":0},
            "Output":{"Print_mesh_exit":0,"Print_mesh_with_prop":0}})
        assert [int(x) for x in re.findall(r"MESH_SOLVE cells=(\d+)",log)] == [cells]*3
        data=summarize(folder/"output")
        # Every rank's solution pieces retain the same connectivity and XY
        # coordinates across the elevation iterations.
        for filename, arrays in data.items():
            if not filename.startswith("moving000."):
                continue
            later=data[filename.replace("moving000.","moving002.",1)]
            assert arrays["Cells/connectivity"]==later["Cells/connectivity"]
            assert arrays["Points/0"][0::3]==later["Points/0"][0::3]
            assert arrays["Points/0"][1::3]==later["Points/0"][1::3]
            assert max(abs(a-b) for a,b in zip(arrays["Points/0"][2::3],later["Points/0"][2::3]))>0
        _,folder,_=run("mesh-only",rank,updates={"Output":{"Print_mesh_with_prop":0}})
        assert list((folder/"output").glob("*_init_mesh*"))
    run("adaptive-rejected",max(args.ranks),updates={"FEM":{"MaxRefinements":1}},error="MaxRefinements")
    run("negative-threshold",max(args.ranks),updates={"Refinement":{"WellMinScreenLength":-1}},error="thresholds must be nonnegative")
    print("Initial mesh tests passed for ranks",args.ranks)

if __name__=="__main__":
    main()
