#ifndef NPSAT_INITIAL_MESH_H
#define NPSAT_INITIAL_MESH_H

// Included after the NPSAT class declaration. All topology changes belong to
// this preparation stage. The solver may subsequently move vertices only.

template <int dim>
void NPSAT<dim>::read_boundary_data()
{
    // Read boundary definitions before refinement so the same geometric predicates
    // can mark cells and later assign boundary IDs for FEM assembly.
    DirBC.set_lateral_matching_tolerances(AQProps.boundary_half_width, AQProps.boundary_min_overlap);
    DirBC.read_data(AQProps.dirichlet_file_names, 1.0, mpi_communicator, 17, AQProps.Dirs.input);
    if (AQProps.shared_flow_input)
        for (const auto &part : DirBC.get_parts()) part.interp->select_steady_step(AQProps.stress_step);

    GHBBoundaries.set_lateral_matching_tolerances(AQProps.boundary_half_width,
                                                   AQProps.boundary_min_overlap);
    GHBBoundaries.read_data(AQProps.ghb_file_name, 1.0, 1.0, mpi_communicator,
                            1000, AQProps.Dirs.input);
    for (const auto &part : GHBBoundaries.get_parts()) {
        part.head_interp->select_steady_step(AQProps.stress_step);
        part.conductance_interp->select_steady_step(AQProps.stress_step);
    }
    NeumannBoundaries.set_lateral_matching_tolerances(AQProps.boundary_half_width,
                                                       AQProps.boundary_min_overlap);
    NeumannBoundaries.read_data(AQProps.neumann_file_name, 1.0, mpi_communicator,
                                2000, AQProps.Dirs.input);
    if (AQProps.shared_flow_input)
        NeumannBoundaries.select_steady_step(AQProps.stress_step);
}

template <int dim>
void NPSAT<dim>::assign_boundary_data()
{
    DirBC.assign_to_triangulation(triangulation, dirichlet_boundary);
    dirichlet_boundary = DirBC.get_function_map();
    GHBBoundaries.assign_to_triangulation(triangulation);
    NeumannBoundaries.assign_to_triangulation(triangulation);
    top_boundary_ids.assign(1, GeometryInfo<dim>::faces_per_cell - 1);
    bottom_boundary_ids.assign(1, GeometryInfo<dim>::faces_per_cell - 2);
    for (const auto &part : DirBC.get_parts()) {
        if (part.kind == npsat_flow::BoundaryKind::TOP)
            top_boundary_ids.push_back(part.boundary_id);
        if (part.kind == npsat_flow::BoundaryKind::BOT)
            bottom_boundary_ids.push_back(part.boundary_id);
    }
}

template <int dim>
void NPSAT<dim>::synchronize_mesh_vertices()
{
    // deal.II requires exactly one owner for each shared vertex. Follow its
    // lowest-subdomain ownership rule before exchanging moved coordinates.
    std::vector<bool> owned = triangulation.get_used_vertices();
    for (const auto &cell : triangulation.active_cell_iterators())
        if (cell->is_artificial() ||
            (cell->is_ghost() && cell->subdomain_id() < triangulation.locally_owned_subdomain()))
            for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v)
                owned[cell->vertex_index(v)] = false;
    triangulation.communicate_locally_moved_vertices(owned);
}

template <int dim>
void NPSAT<dim>::reset_reference_elevation()
{
    // Relative coordinates used by the extruded grid are in [0,100].
    // Undo the preceding displacement without reallocating cells or DoFs.
    std::set<unsigned int> visited;
    for (const auto &cell : mesh_dof_handler.active_cell_iterators())
        if (cell->is_locally_owned())
            for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v)
                if (visited.insert(cell->vertex_index(v)).second)
                    cell->vertex(v)[dim-1] -= mesh_Offset_vertices(cell->vertex_dof_index(v, 0));
    synchronize_mesh_vertices();
}

template <int dim>
void NPSAT<dim>::mark_top_neighborhood()
{
    using Tria = parallel::distributed::Triangulation<dim>;
    using Cell = typename Tria::active_cell_iterator;
    // Depth is the number of face-neighbor layers beyond the top cells.
    // Exchange membership each round so a processor boundary cannot truncate
    // the neighborhood. This also handles a coarse face adjacent to children.
    std::set<CellId> marked;
    for (const auto &cell : triangulation.active_cell_iterators())
        if (cell->is_locally_owned() && cell->face(GeometryInfo<dim>::faces_per_cell-1)->at_boundary())
            marked.insert(cell->id());
    for (unsigned int layer = 0; layer < AQProps.top_refinement_depth; ++layer) {
        GridTools::exchange_cell_data_to_ghosts<unsigned int, Tria>(
            triangulation,
            [&](const Cell &cell) -> unsigned int { return marked.count(cell->id()); },
            [&](const Cell &cell, const unsigned int &value) {
                if (value) marked.insert(cell->id());
            });
        std::set<CellId> next = marked;
        for (const auto &cell : triangulation.active_cell_iterators()) {
            if (!cell->is_locally_owned() || marked.count(cell->id())) continue;
            for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f) {
                if (cell->at_boundary(f)) continue;
                const auto neighbor = cell->neighbor(f);
                if (neighbor->is_active()) {
                    if (marked.count(neighbor->id())) next.insert(cell->id());
                } else {
                    for (unsigned int sf = 0; sf < cell->face(f)->n_children(); ++sf)
                        if (marked.count(cell->neighbor_child_on_subface(f,sf)->id()))
                            next.insert(cell->id());
                }
            }
        }
        marked.swap(next);
    }
    for (const auto &cell : triangulation.active_cell_iterators())
        if (cell->is_locally_owned() && marked.count(cell->id()))
            cell->set_refine_flag();
}

template <int dim>
void NPSAT<dim>::refine_initial_mesh()
{
    // Every local pass takes the union of requested geometric targets. A cell
    // receives at most one refinement per pass; deal.II may additionally
    // refine neighbors to maintain its mesh regularity constraints.
    const unsigned int passes = std::max({AQProps.N_well_refinement,
        AQProps.N_streams_refinement, AQProps.N_top_refinements,
        AQProps.dirichlet_refinements, AQProps.ghb_refinements,
        AQProps.neumann_refinements, AQProps.N_Bnd_refinements});
    for (unsigned int pass = 0; pass < passes; ++pass) {
        if (pass < AQProps.N_top_refinements) mark_top_neighborhood();
        if (pass < AQProps.N_well_refinement && AQProps.have_wells)
            AQProps.wells.flag_cells_for_refinement(triangulation,
                AQProps.well_min_screen_length, AQProps.well_min_screen_cell_fraction);
        if (pass < AQProps.N_streams_refinement && AQProps.have_streams)
            AQProps.streams.flag_cells_for_refinement(triangulation);
        for (const auto &cell : triangulation.active_cell_iterators()) {
            if (!cell->is_locally_owned() || cell->refine_flag_set()) continue;
            for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f) {
                if (!cell->face(f)->at_boundary()) continue;
                if ((pass < AQProps.dirichlet_refinements && DirBC.face_is_dirichlet(cell,f)) ||
                    (pass < AQProps.ghb_refinements && GHBBoundaries.face_is_ghb(cell,f)) ||
                    (pass < AQProps.neumann_refinements && !NeumannBoundaries.matching_parts(cell,f).empty()) ||
                    (pass < AQProps.N_Bnd_refinements && f != GeometryInfo<dim>::faces_per_cell-1)) {
                    cell->set_refine_flag();
                    break;
                }
            }
        }
        unsigned int local_marked = 0;
        for (const auto &cell : triangulation.active_cell_iterators())
            if (cell->is_locally_owned() && cell->refine_flag_set()) ++local_marked;
        if (Utilities::MPI::sum(local_marked, mpi_communicator) == 0) break;

        // Refinement operates on the original extruded geometry. Restore the
        // relative elevations first, then evaluate top/bottom on new vertices.
        reset_reference_elevation();
        triangulation.execute_coarsening_and_refinement();
        UpdateNonConformingElevation();
        pcout << "REFINEMENT pass=" << pass+1
              << " cells=" << triangulation.n_global_active_cells() << std::endl;
    }
}

template <int dim>
void NPSAT<dim>::make_grid()
{
    AquiferGrid::GridGenerator<dim> grid(AQProps);
    grid.make_grid(triangulation);
    read_boundary_data();
    if (AQProps.solver_param.load_solution > 0) {
        load();
        mesh_struct.move_vertices(mesh_dof_handler, mesh_vertices);
    } else {
        triangulation.refine_global(AQProps.N_init_refinement);
        UpdateNonConformingElevation();
        refine_initial_mesh();
    }
    assign_boundary_data();
    pcout << "INITIAL_MESH cells=" << triangulation.n_global_active_cells() << std::endl;
    // Exit mode must produce a useful artifact even when both explicit
    // printing switches are zero.
    if (AQProps.print_init_mesh || (AQProps.print_mesh_exit && !AQProps.print_mesh_with_prop))
        write_initial_mesh();
    if (AQProps.print_mesh_with_prop) write_mesh_properties();
}

template <int dim>
void NPSAT<dim>::write_parallel_mesh(DataOut<dim> &data, const std::string &prefix)
{
    // Match the v2 property export naming convention. Use relative piece
    // names in the PVTU so the whole output directory can be moved together.
    const unsigned int ranks = Utilities::MPI::n_mpi_processes(mpi_communicator);
    const unsigned int digits = Utilities::needed_digits(ranks);
    const auto piece_name = [&](unsigned int rank) {
        return prefix + "." + Utilities::int_to_string(rank, digits) + ".vtu";
    };
    const std::string piece = AQProps.Dirs.output + piece_name(my_rank);
    std::ofstream out(piece.c_str());
    AssertThrow(out.good(), ExcMessage("Cannot open mesh VTU: " + piece));
    data.write_vtu(out);
    out.close();
    AssertThrow(out.good(), ExcMessage("Cannot write mesh VTU: " + piece));
    MPI_Barrier(mpi_communicator);

    // Every rank has finished its local file before the master advertises it.
    if (my_rank == 0) {
        std::vector<std::string> pieces;
        for (unsigned int rank=0; rank<ranks; ++rank) pieces.push_back(piece_name(rank));
        const std::string master = AQProps.Dirs.output + prefix + ".pvtu";
        std::ofstream manifest(master.c_str());
        AssertThrow(manifest.good(), ExcMessage("Cannot open mesh PVTU: " + master));
        data.write_pvtu_record(manifest, pieces);
        manifest.close();
        AssertThrow(manifest.good(), ExcMessage("Cannot write mesh PVTU: " + master));
    }
}

template <int dim>
void NPSAT<dim>::write_initial_mesh()
{
    // DataOut writes real VTK in serial and a distributed VTU/PVTU dataset
    // under MPI. Its patches include only cells owned by the writing rank.
    DataOut<dim> data;
    data.attach_triangulation(triangulation);
    data.build_patches();
    const std::string prefix = AQProps.sim_prefix + "_init_mesh";
    if (Utilities::MPI::n_mpi_processes(mpi_communicator) == 1) {
        std::ofstream out(AQProps.Dirs.output + prefix + ".vtk");
        AssertThrow(out.good(), ExcMessage("Cannot open initial mesh VTK"));
        data.write_vtk(out);
        out.close();
        AssertThrow(out.good(), ExcMessage("Cannot write initial mesh VTK"));
    } else {
        write_parallel_mesh(data, prefix);
    }
}

template <int dim>
void NPSAT<dim>::write_mesh_properties()
{
    // Use a discontinuous nodal visualization field. Every owned cell has its
    // own vertex values and needs no global-size vector or arbitrary averaging
    // of boundary conditions at corners and partition interfaces.
    FE_DGQ<dim> nodal_fe(1);
    DoFHandler<dim> nodal(triangulation);
    nodal.distribute_dofs(nodal_fe);
    enum Field { recharge, kx, ky, kz, sy, ss, porosity, boundary_id,
                 boundary_kind, is_boundary, is_recharge, is_dirichlet,
                 dirichlet_head, is_ghb, ghb_head, ghb_conductance,
                 is_neumann, neumann_flux, proc_id };
    const std::vector<std::string> names = {
        "recharge", "kx", "ky", "kz", "sy", "ss", "porosity",
        "boundary_id", "boundary_kind", "is_boundary", "is_recharge_boundary",
        "is_dirichlet_boundary", "dirichlet_head", "is_ghb_boundary",
        "ghb_head", "ghb_conductance", "is_neumann_boundary", "neumann_flux", "proc_id"
    };
    std::vector<TrilinosWrappers::MPI::Vector> fields(names.size());
    for (auto &field : fields) field.reinit(nodal.locally_owned_dofs(),mpi_communicator);
    const auto &support = nodal_fe.get_unit_support_points();
    const auto &ghb_map = GHBBoundaries.get_function_map();
    std::vector<types::global_dof_index> indices(nodal_fe.dofs_per_cell);
    for (const auto &cell : nodal.active_cell_iterators()) {
        if (!cell->is_locally_owned()) continue;
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < support.size(); ++i) {
            const auto idx = indices[i];
            unsigned int v = 0;
            while (v < GeometryInfo<dim>::vertices_per_cell &&
                   GeometryInfo<dim>::unit_cell_vertex(v).distance(support[i]) > 1e-12) ++v;
            AssertThrow(v < GeometryInfo<dim>::vertices_per_cell, ExcMessage("Expected Q1 vertex"));
            const Point<dim> &point = cell->vertex(v);
            const auto K = AQProps.HK_function->value(point);
            fields[kx][idx]=K[0][0]; fields[ky][idx]=K[1][1];
            fields[kz][idx]=K[dim-1][dim-1];
            fields[sy][idx]=AQProps.specific_yield ? AQProps.specific_yield->interpolate(point,0) : 0;
            fields[ss][idx]=AQProps.specific_storage ? AQProps.specific_storage->interpolate(point,0) : 0;
            fields[porosity][idx]=AQProps.Porosity->interpolate(point,0);
            fields[boundary_id][idx]=-1; fields[boundary_kind][idx]=-1; fields[proc_id][idx]=my_rank;
            // Each incident exterior face contributes its own indicator.
            // At a corner, boundary_kind/id use priority Neumann > GHB >
            // Dirichlet > recharge > ordinary exterior, matching v2's scheme.
            for (unsigned int f=0; f<GeometryInfo<dim>::faces_per_cell; ++f) {
                if (!cell->face(f)->at_boundary()) continue;
                bool incident=false;
                for (unsigned int fv=0; fv<GeometryInfo<dim>::vertices_per_face; ++fv)
                    if (cell->face(f)->vertex_index(fv)==cell->vertex_index(v)) incident=true;
                if (!incident) continue;
                const auto bid=cell->face(f)->boundary_id();
                fields[is_boundary][idx]=1;
                double kind=0;
                if (f==GeometryInfo<dim>::faces_per_cell-1) {
                    fields[recharge][idx]=AQProps.GroundwaterRecharge->interpolate(point,0)*AQProps.solver_param.rch_multiplier;
                    if (std::abs(fields[recharge][idx])>1e-14) { fields[is_recharge][idx]=1; kind=1; }
                }
                const auto dir=dirichlet_boundary.find(bid);
                if (dir!=dirichlet_boundary.end()) {
                    fields[is_dirichlet][idx]=1; fields[dirichlet_head][idx]=dir->second->value(point); kind=2;
                }
                const auto ghb=ghb_map.find(bid);
                if (ghb!=ghb_map.end()) {
                    fields[is_ghb][idx]=1; fields[ghb_head][idx]=ghb->second.head->value(point);
                    fields[ghb_conductance][idx]=ghb->second.conductance->value(point); kind=3;
                }
                const auto *neu=NeumannBoundaries.part_for_boundary_id(bid);
                if (neu) { fields[is_neumann][idx]=1; fields[neumann_flux][idx]=neu->function->value(point); kind=4; }
                if (kind>=fields[boundary_kind][idx]) { fields[boundary_id][idx]=bid; fields[boundary_kind][idx]=kind; }
            }
        }
    }
    DataOut<dim> data;
    data.attach_dof_handler(nodal);
    for (unsigned int i=0; i<fields.size(); ++i) {
        fields[i].compress(VectorOperation::insert);
        data.add_data_vector(fields[i], names[i]);
    }
    data.build_patches(1);
    write_parallel_mesh(data, AQProps.sim_prefix+"_mesh_properties");
}

#endif
