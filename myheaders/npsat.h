#ifndef NPSAT_H
#define NPSAT_H

#include <deal.II/distributed/tria.h>
#include <deal.II/distributed/grid_refinement.h>
#include <deal.II/distributed/solution_transfer.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/utilities.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>

#include <deal.II/lac/trilinos_vector.h>
//#include <deal.II/lac/constraint_matrix.h>
#include <deal.II/lac/affine_constraints.h>

#include <deal.II/grid/grid_tools.h>
#include <deal.II/fe/fe_dgq.h>

#include <random>
#include <ostream>

#include "user_input.h"
#include "make_grid.h"
#include "dsimstructs.h"
#include "mesh_struct.h"
#include "neumann_boundary.h"
#include "BC/ghb_bc.h"
#include "BC/dirichlet_bc.h"
#include "steady_state.h"
//#include "mix_mesh.h"
#include "nanoflann_structures.h"
#include "particle_tracking.h"
#include "streamlines.h"

//#include "helper_functions.h"


using namespace dealii;

/*!
 * \brief The NPSAT class is the main class that makes use of every other functionality of this programm
 */
template <int dim>
class NPSAT{
public:
    //! The contructor requires the user inputs structure. Besides initializing all default deall parameters,
    //! the construcotr generates the initial mesh and reads the dirichlet boundary conditions.
    NPSAT(AquiferProperties<dim>& AQP);

    //! The destructor frees the dof handles
    ~NPSAT();

    //! The solve method starts the simulation
    //void solve();

    //! Solve on fixed connectivity; unconfined iterations move elevations.
    void solve_refine();

    void particle_tracking();

    void printVelocityField(ConductivityFunction<dim> &HK_function, bool graph);
    void save_ichnos_data(const ConductivityFunction<dim> &conductivity);

    void printGWrecharge(npsat_flow::InterpolationFunction<dim> &RCH_function);

    void printElementConnectivity();

private:
    MPI_Comm                                  	mpi_communicator;
    parallel::distributed::Triangulation<dim> 	triangulation;
    DoFHandler<dim>                             dof_handler;
    FE_Q<dim>                                 	fe;
    AffineConstraints<double>                   Headconstraints;

    TrilinosWrappers::MPI::Vector               locally_relevant_solution;
    TrilinosWrappers::MPI::Vector               system_rhs;

    // Moving mesh data
    DoFHandler<dim>                             mesh_dof_handler;
    FESystem<dim>                              	mesh_fe;
    TrilinosWrappers::MPI::Vector               mesh_vertices;
    TrilinosWrappers::MPI::Vector               distributed_mesh_vertices;
    TrilinosWrappers::MPI::Vector               mesh_Offset_vertices;
    TrilinosWrappers::MPI::Vector               distributed_mesh_Offset_vertices;
    IndexSet                                    mesh_locally_owned;
    IndexSet                                    mesh_locally_relevant;
    AffineConstraints<double>                   mesh_constraints;
    //mix_mesh<dim-1>                             top_grid;
    //mix_mesh<dim-1>                             bottom_grid;
    std::shared_ptr<npsat_flow::ScatteredSpatialInterpolant<dim>>             newTopFnc;





    AquiferProperties<dim>                      AQProps;

    Mesh_struct<dim>                            mesh_struct;

    // Boundary Conditions
    std::map<types::boundary_id, const Function<dim>* >             dirichlet_boundary;
    npsat_flow::DirichletBoundary<dim>          DirBC;
    npsat_flow::GHBBoundary<dim>                GHBBoundaries;
    npsat_flow::NeumannBoundary<dim>            NeumannBoundaries;
    std::vector<int>                            top_boundary_ids;
    std::vector<int>                            bottom_boundary_ids;

    ConditionalOStream                        	pcout;
    int                                         my_rank;

    void make_grid();
    //void create_dim_1_grids();
    void create_top_scatter_func();
    void read_boundary_data();
    void assign_boundary_data();
    void refine_initial_mesh();
    void mark_top_neighborhood();
    void reset_reference_elevation();
    void synchronize_mesh_vertices();
    void write_parallel_mesh(DataOut<dim> &data, const std::string &prefix);
    void write_initial_mesh();
    void write_mesh_properties();
    void print_mesh();
    void save();
    void load();
    void read_Particles_from_file(std::vector<Streamline<dim> > &Streamlines);

    void UpdateNonConformingElevation();
    // False during initial geometry construction; true only when the solved
    // water table supplies the new top elevation. This never changes topology.
    bool update_elevation_from_head = false;
};

template <int dim>
NPSAT<dim>::NPSAT(AquiferProperties<dim>& AQP)
    :
    mpi_communicator (MPI_COMM_WORLD),
    triangulation (mpi_communicator,
                    typename Triangulation<dim>::MeshSmoothing
                    (Triangulation<dim>::smoothing_on_refinement |
                    Triangulation<dim>::limit_level_difference_at_vertices)),
    dof_handler (triangulation),
    fe (1),
    mesh_dof_handler (triangulation),
    mesh_fe (FE_Q<dim>(1),1),
    AQProps(AQP),
    mesh_struct(AQP.xy_thres, AQP.z_thres),
    pcout(std::cout,(Utilities::MPI::this_mpi_process(mpi_communicator) == 0))
{
    //user_input = CLI;
    my_rank = Utilities::MPI::this_mpi_process(mpi_communicator);
    pcout << "Simulation started at \n" << print_current_time() << std::endl;
    make_grid();
}

template <int dim>
NPSAT<dim>::~NPSAT(){
    dof_handler.clear();
    mesh_dof_handler.clear();
    mesh_struct.folder_Path = AQProps.Dirs.output;
}

// Mesh preparation, refinement and diagnostic output are implemented separately
// from the flow driver to keep topology changes confined to initialization.
#include "initial_mesh.h"
#include "ichnos_export.h"

template<int dim>
void NPSAT<dim>::UpdateNonConformingElevation()
{
    // At entry, vertex z contains the reference fraction scaled by 100.
    // The deformed elevation interpolates from bottom to the input surface
    // (initialization) or the most recent solved water table (unconfined).
    mesh_dof_handler.distribute_dofs(mesh_fe);
    mesh_locally_owned = mesh_dof_handler.locally_owned_dofs();
    DoFTools::extract_locally_relevant_dofs(mesh_dof_handler, mesh_locally_relevant);
    mesh_vertices.reinit(mesh_locally_owned, mesh_locally_relevant, mpi_communicator);
    mesh_Offset_vertices.reinit(mesh_locally_owned, mesh_locally_relevant, mpi_communicator);
    distributed_mesh_vertices.reinit(mesh_locally_owned, mpi_communicator);
    distributed_mesh_Offset_vertices.reinit(mesh_locally_owned, mpi_communicator);

    mesh_constraints.clear();
    mesh_constraints.reinit(mesh_locally_relevant);
    DoFTools::make_hanging_node_constraints(mesh_dof_handler, mesh_constraints);
    mesh_constraints.close();

    std::set<types::global_dof_index> visited;
    for (const auto &cell : mesh_dof_handler.active_cell_iterators()) {
        if (!cell->is_locally_owned()) continue;
        for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v) {
            const auto idx = cell->vertex_dof_index(v, 0);
            if (!mesh_locally_owned.is_element(idx) || !visited.insert(idx).second) continue;
            const auto &point = cell->vertex(v);
            const double top = update_elevation_from_head ? newTopFnc->interpolate(point, 0)
                                                    : AQProps.top_elevation->interpolate(point, 0);
            const double bottom = AQProps.bottom_elevation->interpolate(point, 0);
            const double fraction = point[dim-1]/100.0;
            const double elevation = bottom + fraction*(top-bottom);
            distributed_mesh_vertices[idx] = elevation;
            distributed_mesh_Offset_vertices[idx] = elevation-point[dim-1];
        }
    }

    // Constrain the elevations and displacements consistently. Hanging nodes
    // must stay on the coarse face so adjacent cells share the same geometry.
    distributed_mesh_vertices.compress(VectorOperation::insert);
    distributed_mesh_Offset_vertices.compress(VectorOperation::insert);
    mesh_constraints.distribute(distributed_mesh_vertices);
    mesh_constraints.distribute(distributed_mesh_Offset_vertices);
    mesh_vertices = distributed_mesh_vertices;
    mesh_Offset_vertices = distributed_mesh_Offset_vertices;
    for (const auto &cell : mesh_dof_handler.active_cell_iterators())
        if (cell->is_locally_owned())
            for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v)
                cell->vertex(v)[dim-1] = mesh_vertices(cell->vertex_dof_index(v,0));
    synchronize_mesh_vertices();
}

template <int dim>
void NPSAT<dim>::solve_refine(){

    // The input stage already constructed the selected conductivity tensor.
    ConductivityFunction<dim> *HK_function = AQProps.HK_function;

    npsat_flow::InterpolationFunction<dim> GR_funct(AQProps.GroundwaterRecharge);

    SimPrintFlags printing_flags;
    printing_flags.top_point_cloud = AQProps.print_point_top_cloud;
    printing_flags.print_vtk = AQProps.print_solution_vtk;
    printing_flags.print_velocity = AQProps.print_velocity_cloud;
    printing_flags.print_BND = AQProps.print_bnd_cond;



    for (int iter = 0; iter < (AQProps.confined ? 1 : AQProps.solver_param.NonLinearIter); ++iter){
        pcout << "|----------- Iteration : " << iter << " -------------|" << std::endl;

        assign_boundary_data();
        pcout << "MESH_SOLVE cells=" << triangulation.n_global_active_cells() << std::endl;
        GWFLOW<dim> gw(mpi_communicator,
                       dof_handler,
                       fe,
                       Headconstraints,
                       locally_relevant_solution,
                       system_rhs,
                       dirichlet_boundary,
                       HK_function[0],
                       GR_funct,
                       GHBBoundaries,
                       NeumannBoundaries,
                       top_boundary_ids,
                        AQProps.solver_param);

        gw.Simulate(iter,
                    AQProps.Dirs.output + AQProps.sim_prefix,
                    triangulation, AQProps.wells, AQProps.streams, printing_flags);

        // A confined model has a fixed geometry. For unconfined flow the
        // latest head defines the free surface. Recover the original relative
        // elevations and move only z; never execute refinement in this loop.
        if (!AQProps.confined && iter + 1 < AQProps.solver_param.NonLinearIter) {
            pcout << "Updating mesh elevations on fixed connectivity..." << std::endl;
            newTopFnc.reset();
            create_top_scatter_func();
            update_elevation_from_head = true;
            reset_reference_elevation();
            UpdateNonConformingElevation();
        }
    }

    // Export only the final solved geometry and head field.
    if (AQProps.ichnos.enabled) save_ichnos_data(*HK_function);

    if (AQProps.solver_param.save_solution > 0)
        save();
    if (AQProps.print_velocity_cloud > 0){
        printVelocityField(HK_function[0], AQProps.print_element_graph > 0);
        if (AQProps.print_element_graph > 0)
            printElementConnectivity();
    }


    if (AQProps.print_GW_rch > 0)
        printGWrecharge(GR_funct);


    pcout << "Simulation ended at \n" << print_current_time() << std::endl;

}



template<int dim>
void NPSAT<dim>::create_top_scatter_func(){
    unsigned int my_rank = Utilities::MPI::this_mpi_process(mpi_communicator);
    unsigned int n_proc = Utilities::MPI::n_mpi_processes(mpi_communicator);
    std::map<int,Point<dim> > topPoints;
    typename std::map<int,Point<dim> >::iterator itTop;
    std::vector<std::vector<int>> Elements;

    QTrapez<dim-1> face_trapez_formula;
    FEFaceValues<dim> fe_face_values(fe, face_trapez_formula, update_values);
    std::vector< double > values(face_trapez_formula.size());
    std::vector<unsigned int> face_dof_indices(fe.dofs_per_face);

    unsigned int iTopface = GeometryInfo<dim>::faces_per_cell-1;

    for(const auto &cell : dof_handler.active_cell_iterators()){
        if (cell->is_locally_owned()){
            if(cell->face(iTopface)->at_boundary()){
                fe_face_values.reinit (cell, iTopface);
                cell->face(iTopface)->get_dof_indices(face_dof_indices);
                fe_face_values.get_function_values(locally_relevant_solution, values);
                for (unsigned int ii = 0; ii < face_trapez_formula.size(); ++ii){
                    itTop = topPoints.find(face_dof_indices[ii]);
                    if (itTop == topPoints.end()){
                        Point<dim> temp_point_dim = cell->face(iTopface)->vertex(ii);
                        temp_point_dim[dim-1] = values[ii];
                        //std::cout << temp_point_dim << std::endl;
                        topPoints.insert(std::pair<int, Point<dim> >(face_dof_indices[ii], temp_point_dim));
                    }
                }
                if (dim == 2){
                    std::vector<int>tmp;
                    tmp.push_back(face_dof_indices[0]);
                    tmp.push_back(face_dof_indices[1]);
                    Elements.push_back(tmp);
                }
                else if (dim == 3){
                    std::vector<int>tmp;
                    tmp.push_back(face_dof_indices[0]);
                    tmp.push_back(face_dof_indices[1]);
                    tmp.push_back(face_dof_indices[2]);
                    Elements.push_back(tmp);
                    std::vector<int>tmp1;
                    tmp1.push_back(face_dof_indices[1]);
                    tmp1.push_back(face_dof_indices[3]);
                    tmp1.push_back(face_dof_indices[2]);
                    Elements.push_back(tmp1);
                }
            }
        }
    }
    std::cout << "Rank: " << my_rank << " has: " << topPoints.size()
              << " top and: " << Elements.size() << " bottom" << std::endl;

    if (n_proc > 1){
        MPI_Barrier(mpi_communicator);
        std::vector<int> Number_of_Points;
        std::vector<int> Number_of_Elements;
        std::vector<std::vector<int>> doftop(n_proc);
        std::vector<std::vector<double>> xpnt(n_proc);
        std::vector<std::vector<double>> ypnt(n_proc);
        std::vector<std::vector<double>> zpnt(n_proc);
        std::vector<std::vector<int>> iA(n_proc);
        std::vector<std::vector<int>> iB(n_proc);
        std::vector<std::vector<int>> iC(n_proc);

        for (itTop = topPoints.begin(); itTop != topPoints.end(); ++ itTop){
            doftop[my_rank].push_back(itTop->first);
            xpnt[my_rank].push_back(itTop->second[0]);
            if (dim == 2){
                zpnt[my_rank].push_back(itTop->second[1]);
            }
            else{
                ypnt[my_rank].push_back(itTop->second[1]);
                zpnt[my_rank].push_back(itTop->second[2]);
            }
        }

        for (unsigned int i = 0; i < Elements.size(); ++i){
            iA[my_rank].push_back(Elements[i][0]);
            iB[my_rank].push_back(Elements[i][1]);
            if (dim == 3)
                iC[my_rank].push_back(Elements[i][2]);
        }

        MPI_Barrier(mpi_communicator);
        // Send Receive points
        Send_receive_size(static_cast<unsigned int>(doftop[my_rank].size()), n_proc, Number_of_Points, mpi_communicator);
        Sent_receive_data<int>(doftop, Number_of_Points, my_rank, mpi_communicator, MPI_INT);
        Sent_receive_data<double>(xpnt, Number_of_Points, my_rank, mpi_communicator, MPI_DOUBLE);
        if (dim == 3)
            Sent_receive_data<double>(ypnt, Number_of_Points, my_rank, mpi_communicator, MPI_DOUBLE);
        Sent_receive_data<double>(zpnt, Number_of_Points, my_rank, mpi_communicator, MPI_DOUBLE);

        // Send receive the elements
        Send_receive_size(static_cast<unsigned int>(iA[my_rank].size()), n_proc, Number_of_Elements, mpi_communicator);
        Sent_receive_data<int>(iA, Number_of_Elements, my_rank, mpi_communicator, MPI_INT);
        Sent_receive_data<int>(iB, Number_of_Elements, my_rank, mpi_communicator, MPI_INT);
        if (dim == 3)
            Sent_receive_data<int>(iC, Number_of_Elements, my_rank, mpi_communicator, MPI_INT);

        // Each processors will loop through the data sent from the other processors and get the ones
        // that is missing
        for (unsigned int i_proc = 0; i_proc < n_proc; ++i_proc){
            if (i_proc == my_rank)
                continue;
            // Get the points
            for (unsigned int i = 0; i < doftop[i_proc].size(); ++i){
                itTop = topPoints.find(doftop[i_proc][i]);
                if (itTop == topPoints.end()){
                    Point<dim> temp_point_dim;
                    temp_point_dim[0] = xpnt[i_proc][i];
                    if (dim == 2){
                        temp_point_dim[1] = zpnt[i_proc][i];
                    }
                    else if (dim == 3){
                        temp_point_dim[1] = ypnt[i_proc][i];
                        temp_point_dim[2] = zpnt[i_proc][i];
                    }
                    //std::cout << "sent " << temp_point_dim << std::endl;
                    topPoints.insert(std::pair<int, Point<dim> >(doftop[i_proc][i], temp_point_dim));
                }
            }

            // Get the elements
            for (unsigned int i = 0; i < iA[i_proc].size(); ++i){
                std::vector<int> elem;
                elem.push_back(iA[i_proc][i]);
                elem.push_back(iB[i_proc][i]);
                if (dim == 3)
                    elem.push_back(iC[i_proc][i]);
                Elements.push_back(elem);
            }
        }
    }

    std::cout << "Rank: " << my_rank << " has: " << topPoints.size()
              << " top and: " << Elements.size() << " bottom" << std::endl;

    newTopFnc = std::make_shared<npsat_flow::ScatteredSpatialInterpolant<dim>>(npsat_flow::InterpRegion2D<dim>());
    newTopFnc->set_surface_data(topPoints, Elements);
}

template <int dim>
void NPSAT<dim>::particle_tracking(){
    pcout << "PARTICLE TRACKING..." << std::endl;
    pcout << "Started at \n" << print_current_time() << std::endl;
    unsigned int n_proc = Utilities::MPI::n_mpi_processes(mpi_communicator);

    npsat_flow::InterpolationFunction<dim> porosity_fnc(AQProps.Porosity);

    Particle_Tracking<dim> pt(mpi_communicator,
                         dof_handler, fe,
                         Headconstraints,
                         locally_relevant_solution,
                         system_rhs,
                         AQProps.HK_function[0],
                         porosity_fnc,
                         AQProps.part_param);

    //pt.average_velocity_field(velocity_dof_handler,velocity_fe);
    //pt.calculate_RT0_velocity_field();
    pt.average_velocity_field1(AQProps.print_Average_Velocity);

    std::vector<Streamline<dim>> All_streamlines;
    std::vector<std::vector<Streamline<dim>>> part_of_streamlines(n_proc);

    MPI_Barrier(mpi_communicator);
    if (my_rank == 0){
        if (AQProps.part_param.trace_wells > 0)
            AQProps.wells.distribute_particles(All_streamlines,
                                               AQProps.part_param.Wells_N_per_layer,
                                               AQProps.part_param.Wells_N_Layers,
                                               AQProps.part_param.radius,
                                               AQProps.part_param.PartDistribType);

        read_Particles_from_file(All_streamlines);
    }
    MPI_Barrier(mpi_communicator);


    int part_done[1];
    part_done[0] = 0;
    int particle_iter = 0;
    while (true){
        part_of_streamlines[my_rank].clear();
        MPI_Barrier(mpi_communicator);
        if (my_rank == 0){
            std::default_random_engine generator;
            // create a subvector of streamlines
            unsigned int N = AQProps.part_param.Nparallel_particles;
            if (All_streamlines.size() < N + 1000){ // This should be 1000 an maybe over, but set it to 10 for debug
                N = All_streamlines.size();
            }
            for (unsigned int i = 0 ; i < N; ++i){
                if (All_streamlines.size() == 0)
                    break;

                std::uniform_int_distribution<int> distribution(0, All_streamlines.size()-1);
                int ii = distribution(generator);
                part_of_streamlines[my_rank].push_back(All_streamlines[ii]);
                All_streamlines.erase(All_streamlines.begin() + ii);
            }
            if (All_streamlines.size() == 0)
                part_done[0] = 1;
            pcout << "      There are " << All_streamlines.size()  << " particles to trace" << std::endl;
        }

        MPI_Barrier(mpi_communicator);
        Sent_receive_streamlines_all_to_all(part_of_streamlines, my_rank, n_proc, mpi_communicator);
        //std::cout << "I'm proc " << my_rank << " and have " << part_of_streamlines[my_rank].size() << " to trace" << std::endl;
        MPI_Barrier(mpi_communicator);

        pt.trace_particles(part_of_streamlines[my_rank], particle_iter++);

        // Processor 0 which is responsible to send out the streamlines will
        // broadcast if there are more streamlines to trace
        MPI_Bcast( part_done, 1, MPI_INT, 0, mpi_communicator);
        if (part_done[0] == 1)
            break;
    }
    pcout << "Particle tracking ended at \n" << print_current_time() << std::endl;
    pcout << "To gather the streamlines use the following command: \n"
          << "npsat -p " << AQProps.main_param_file
          << " -g " << n_proc << " " << particle_iter << " -e # of expected entities" << std::endl;

}

template <int dim>
void NPSAT<dim>::print_mesh(){
    pcout << "\t Printing mesh only..." << std::endl << std::flush;
    DataOut<dim> data_out;
    data_out.attach_dof_handler (dof_handler);
    Vector<float> subdomain (triangulation.n_active_cells());
    for (unsigned int i = 0; i < subdomain.size(); ++i){
        subdomain(i) = triangulation.locally_owned_subdomain();
    }
    data_out.add_data_vector (subdomain, "subdomain");
    data_out.build_patches ();

    const std::string filename = ("Current_Mesh_" +
                                  Utilities::int_to_string
                                  (triangulation.locally_owned_subdomain(), 4));

    std::ofstream output ((filename + ".vtu").c_str());
    data_out.write_vtu (output);
    if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0){
        std::vector<std::string> filenames;
        for (unsigned int i=0; i < Utilities::MPI::n_mpi_processes(mpi_communicator); ++i){
            filenames.push_back ("Current_Mesh_" +
                                 Utilities::int_to_string
                                 (triangulation.locally_owned_subdomain(), 4) +
                                 ".vtu");
        }
        const std::string pvtu_master_filename = ("Current_Mesh_.pvtu");
        std::ofstream pvtu_master (pvtu_master_filename.c_str());
        data_out.write_pvtu_record(pvtu_master, filenames);
    }
}

template <int dim>
void NPSAT<dim>::save(){
    pcout << "Saving snapshot..." << std::endl << std::flush;
    // preparing the solution
    std::vector<const TrilinosWrappers::MPI::Vector *> x_system(1);
    x_system[0] = &locally_relevant_solution;
    parallel::distributed::SolutionTransfer<dim, TrilinosWrappers::MPI::Vector> sol_trans(dof_handler);
    sol_trans.prepare_for_serialization (x_system);

    // preparing the mesh vertices
    std::vector<const TrilinosWrappers::MPI::Vector *> x_fs_system (1);
    x_fs_system[0] = &mesh_vertices;
    parallel::distributed::SolutionTransfer<dim, TrilinosWrappers::MPI::Vector> msh_trans(mesh_dof_handler);
    msh_trans.prepare_for_serialization(x_fs_system);

    const std::string filename = (AQProps.Dirs.output + AQProps.sim_prefix + AQProps.solution_suffix + ".npsat");
    triangulation.save(filename.c_str());
}

template <int dim>
void NPSAT<dim>::load(){
    const std::string filename = (AQProps.Dirs.output + AQProps.sim_prefix + AQProps.solution_suffix + ".npsat");
    std::ifstream  datafile(filename.c_str());
    if (!datafile.good()){
        pcout << "Can't load the snapshot " << filename << std::endl;
        return;
    }
    else{
        pcout << "Loading snapshot..." << std::endl << std::flush;
        triangulation.load(filename.c_str());

        dof_handler.distribute_dofs (fe);

        pcout << "number of locally owned cells: "
              << triangulation.n_locally_owned_active_cells() << std::endl;

        pcout << " Number of active cells: "
              << triangulation.n_global_active_cells()
              << std::endl
              << " Number of degrees of freedom: "
              << dof_handler.n_dofs()
              << std::endl << std::flush;

        IndexSet    locally_owned_dofs;
        IndexSet    locally_relevant_dofs;
        locally_owned_dofs = dof_handler.locally_owned_dofs ();
        DoFTools::extract_locally_relevant_dofs(dof_handler, locally_relevant_dofs);
        locally_relevant_solution.reinit (locally_owned_dofs,
                                          locally_relevant_dofs, mpi_communicator);

        TrilinosWrappers::MPI::Vector distributed_system(locally_owned_dofs, mpi_communicator);
        std::vector<TrilinosWrappers::MPI::Vector *> x_system(1);
        x_system[0] = & (distributed_system);
        parallel::distributed::SolutionTransfer<dim, TrilinosWrappers::MPI::Vector> sol_trans(dof_handler);
        sol_trans.deserialize (x_system);
        locally_relevant_solution = distributed_system;

        Headconstraints.clear();
        Headconstraints.reinit(locally_relevant_dofs);
        DoFTools::make_hanging_node_constraints (dof_handler, Headconstraints);
        Headconstraints.close();


        mesh_dof_handler.distribute_dofs(mesh_fe);
        mesh_locally_owned = mesh_dof_handler.locally_owned_dofs();
        DoFTools::extract_locally_relevant_dofs (mesh_dof_handler, mesh_locally_relevant);
        mesh_vertices.reinit (mesh_locally_owned,
                              mesh_locally_relevant, mpi_communicator);
        TrilinosWrappers::MPI::Vector distributed_mesh_system(mesh_locally_owned, mpi_communicator);
        std::vector<TrilinosWrappers::MPI::Vector *> fs_system(1);

        parallel::distributed::SolutionTransfer<dim, TrilinosWrappers::MPI::Vector> msh_trans(mesh_dof_handler);
        fs_system[0] = & (distributed_mesh_system);
        msh_trans.deserialize(fs_system);
        mesh_vertices = distributed_mesh_system;
    }
}

template <int dim>
void NPSAT<dim>::read_Particles_from_file(std::vector<Streamline<dim>> &Streamlines){
    if (AQProps.part_param.Particles_in_file.empty())
        return;
    const std::string filename = (AQProps.Dirs.input + AQProps.part_param.Particles_in_file);
    std::ifstream  datafile(filename.c_str());
    if (!datafile.good()){
        pcout << "Can't load the particle file " << filename << std::endl;
        return;
    }
    else{
        char buffer[512];
        unsigned int Nparticles, IDE, IDS;
        double Xcoord, Ycoord, Zcoord;
        datafile.getline(buffer,512);
        std::istringstream inp1(buffer);
        inp1 >> Nparticles;

        for (unsigned int i = 0; i < Nparticles; i++){
            datafile.getline(buffer,512);
            std::istringstream inp(buffer);
            Point<dim> p;
            inp >> IDE;
            inp >> IDS;
            inp >> Xcoord;
            p[0] = Xcoord;
            inp >> Ycoord;
            p[1] = Ycoord;
            if (dim == 3){
                inp >> Zcoord;
                p[2] = Zcoord;
            }
            Streamlines.push_back(Streamline<dim>(IDE, IDS, p));
        }
    }
}


template <int dim>
void NPSAT<dim>::printVelocityField(ConductivityFunction<dim>& HK_function, bool graph){
    const std::string vel_filename = (AQProps.Dirs.output + AQProps.sim_prefix + "_" +
                                      Utilities::int_to_string(my_rank,4) + ".vel");

    pcout << "Printing velocity field in: " <<  (AQProps.Dirs.output + AQProps.sim_prefix + "xxxx.vel") << std::endl;

    std::ofstream vel_stream_file;
    vel_stream_file.open(vel_filename.c_str());

    int n_quad_points = 1;

    const QGauss<dim> quadrature_formula1(1);
    const QGauss<dim> quadrature_formula2(2);
    const QGauss<dim-1> face_quadrature_formula(2);
    const unsigned int   n_q_points1 = quadrature_formula1.size();
    const unsigned int   n_q_points2 = quadrature_formula2.size();
    const unsigned int   n_face_q_points = face_quadrature_formula.size();
    FEValues<dim> fe_values1 (fe, quadrature_formula1,
                             update_values    |  update_gradients |
                             update_quadrature_points |
                             update_JxW_values);
    FEValues<dim> fe_values2 (fe, quadrature_formula2,
                              update_values    |  update_gradients |
                              update_quadrature_points |
                              update_JxW_values);
    FEFaceValues<dim> fe_face_values (fe, face_quadrature_formula,
                                      update_values  | update_gradients |
                                      update_quadrature_points |
                                      update_JxW_values);

    std::vector<Tensor<2,dim> > hydraulic_conductivity_values1(n_q_points1);
    std::vector<Tensor<1, dim> > hgrad1(n_q_points1);
    std::vector<Tensor<2,dim> > hydraulic_conductivity_values2(n_q_points2);
    std::vector<Tensor<1, dim> > hgrad2(n_q_points2);
    std::vector<Tensor<2,dim> > hydraulic_conductivity_values_face(n_face_q_points);
    std::vector<Tensor<1, dim> > hgrad_face(n_face_q_points);
    Tensor<1,dim> KdH;

    //std::vector<Point<dim>> cell_vertices(GeometryInfo<dim>::vertices_per_cell);
    //std::vector<Point<dim>> face_vertices(GeometryInfo<dim>::vertices_per_face);

    unsigned int topfaceid = GeometryInfo<dim>::faces_per_cell - 1;
    double m = AQProps.multiplier_velocity_print;

    typename DoFHandler<dim>::active_cell_iterator
    cell = dof_handler.begin_active(),
    endc = dof_handler.end();
    double shape_value;
    for (; cell!=endc; ++cell){
        if (cell->is_locally_owned()){
            double diameter = cell->diameter();
            BoundingBox<dim> BB = cell->bounding_box();
            // This pair containts the points of the Bounding Box. the first point of the pair is the lower corner
            // and the second point is the upper corner of the box
            std::pair<Point<dim>, Point<dim>> bb_points = BB.get_boundary_points();
            double cell_ratio = 0;
            if (dim == 3){
                double dx_cell = bb_points.second[0] - bb_points.first[0];
                double dy_cell = bb_points.second[1] - bb_points.first[1];
                double dz_cell = bb_points.second[2] - bb_points.first[2];
                cell_ratio = std::max(dx_cell, dy_cell)/dz_cell;
            }
            else if (dim == 2){
                double dx_cell = bb_points.second[0] - bb_points.first[0];
                double dy_cell = bb_points.second[1] - bb_points.first[1];
                cell_ratio = dx_cell/dy_cell;
            }

            bool is_cell_top = false;
            if (cell->face(topfaceid)->at_boundary())
                is_cell_top = true;
            else{
                if (!cell->neighbor(topfaceid)->has_children()){
                    if (cell->neighbor(topfaceid)->face(topfaceid)->at_boundary())
                        is_cell_top = true;
                }
            }


            if (is_cell_top){
                // For the top layer use higher order values
                fe_values2.reinit (cell);
                fe_values2.get_function_gradients(locally_relevant_solution, hgrad2);
                std::vector<Point<dim>> quad_points = fe_values2.get_quadrature_points();
                HK_function.value_list(quad_points, hydraulic_conductivity_values2);
                //for (unsigned int i = 0; i < GeometryInfo<dim>::vertices_per_cell; ++i){
                //    cell_vertices[i] = cell->vertex(i);
                //}
                for (unsigned int q_point=0; q_point < n_q_points2; ++q_point){
                    KdH = hydraulic_conductivity_values2[q_point]*hgrad2[q_point];
                    //Point<dim> p;
                    //for (unsigned int i = 0; i < GeometryInfo<dim>::vertices_per_cell; ++i){
                    //    shape_value = fe_values2.shape_value(i,q_point);
                    //    for (unsigned int idim = 0; idim < dim; ++idim){
                    //        p[idim] = p[idim] + shape_value*cell_vertices[i](idim);
                    //    }
                    //}
                    if (dim == 2){
                        vel_stream_file << std::setprecision(2) << std::fixed
                                        << quad_points[q_point][0] << " " << quad_points[q_point][1] << " "
                                        << std::setprecision(6) << std::fixed
                                        << -m*KdH[0] << " " << -m*KdH[1] << " ";
                    }
                    else if (dim == 3){
                        vel_stream_file << std::setprecision(2) << std::fixed
                                        << quad_points[q_point][0] << " " << quad_points[q_point][1] << " " << quad_points[q_point][2] << " "
                                        << std::setprecision(6) << std::fixed
                                        << -m*KdH[0] << " " << -m*KdH[1] << " " << -m*KdH[2] << " ";
                    }
                    vel_stream_file << cell->subdomain_id() << " " << std::setprecision(1) << std::fixed << diameter << " " << cell_ratio;
                    if (graph){
                        vel_stream_file << " " << cell->id().to_string() <<  std::endl;
                    }
                    else{
                        vel_stream_file <<  std::endl;
                    }

                }

                // Print the velocity on the top face also if its on the top boundary
                if (cell->face(topfaceid)->at_boundary()){
                    fe_face_values.reinit (cell, topfaceid);
                    fe_face_values.get_function_gradients(locally_relevant_solution, hgrad_face);
                    std::vector<Point<dim>> quad_points = fe_face_values.get_quadrature_points();
                    HK_function.value_list(quad_points, hydraulic_conductivity_values_face);
                    for (unsigned int q_point=0; q_point < n_face_q_points; ++q_point) {
                        KdH = hydraulic_conductivity_values_face[q_point] * hgrad_face[q_point];
                        if (dim == 2){
                            vel_stream_file << std::setprecision(2) << std::fixed
                                            << quad_points[q_point][0] << " " << quad_points[q_point][1] << " "
                                            << std::setprecision(6) << std::fixed
                                            << -m*KdH[0] << " " << -m*KdH[1] << " ";
                        }
                        else if (dim == 3){
                            vel_stream_file << std::setprecision(2) << std::fixed
                                            << quad_points[q_point][0] << " " << quad_points[q_point][1] << " " << quad_points[q_point][2] << " "
                                            << std::setprecision(6) << std::fixed
                                            << -m*KdH[0] << " " << -m*KdH[1] << " " << -m*KdH[2] << " ";
                        }
                        vel_stream_file << cell->subdomain_id() << " " << std::setprecision(1) << std::fixed << diameter << " " << cell_ratio;
                        if (graph){
                            vel_stream_file << " " << cell->id().to_string() <<  std::endl;
                        }
                        else{
                            vel_stream_file <<  std::endl;
                        }
                    }
                }
            }
            else{
                fe_values1.reinit (cell);
                fe_values1.get_function_gradients(locally_relevant_solution, hgrad1);
                std::vector<Point<dim>> quad_points = fe_values1.get_quadrature_points();
                HK_function.value_list(quad_points, hydraulic_conductivity_values1);
                //for (unsigned int i = 0; i < GeometryInfo<dim>::vertices_per_cell; ++i){
                //    cell_vertices[i] = cell->vertex(i);
                //}
                for (unsigned int q_point=0; q_point < n_q_points1; ++q_point){
                    KdH = hydraulic_conductivity_values1[q_point]*hgrad1[q_point];
                    //Point<dim> p;
                    //for (unsigned int i = 0; i < GeometryInfo<dim>::vertices_per_cell; ++i){
                    //    shape_value = fe_values1.shape_value(i,q_point);
                    //    for (unsigned int idim = 0; idim < dim; ++idim){
                    //        p[idim] = p[idim] + shape_value*cell_vertices[i](idim);
                    //    }
                    //}

                    if (dim == 2){
                        vel_stream_file << std::setprecision(2) << std::fixed
                                        << quad_points[q_point][0] << " " << quad_points[q_point][1] << " "
                                        << std::setprecision(6) << std::fixed
                                        << -m*KdH[0] << " " << -m*KdH[1] << " ";
                    }
                    else if (dim == 3){
                        vel_stream_file << std::setprecision(2) << std::fixed
                                        << quad_points[q_point][0] << " " << quad_points[q_point][1] << " " << quad_points[q_point][2] << " "
                                        << std::setprecision(6) << std::fixed
                                        << -m*KdH[0] << " " << -m*KdH[1] << " " << -m*KdH[2] << " ";
                    }
                    vel_stream_file << cell->subdomain_id() << " " << std::setprecision(1) << std::fixed << diameter << " " << cell_ratio;
                    if (graph){
                        vel_stream_file << " " << cell->id().to_string() <<  std::endl;
                    }
                    else{
                        vel_stream_file <<  std::endl;
                    }
                }
            }
        }
    }
    vel_stream_file.close();
}

template <int dim>
void NPSAT<dim>::printGWrecharge(npsat_flow::InterpolationFunction<dim> &RCH_function) {
    if (dim != 3 ){
        pcout << "Printing recharge in other than 3D is not supported yet" << std::endl;
        return;
    }
    const std::string rch_filename = (AQProps.Dirs.output + AQProps.sim_prefix + "_" +
                                      Utilities::int_to_string(my_rank,4) + ".rch");
    pcout << "Printing Groundwater recharge in: " <<  (AQProps.Dirs.output + AQProps.sim_prefix + "xxxx.vel") << std::endl;
    std::ofstream rch_stream;
    rch_stream.open(rch_filename);

    const QGauss<dim-1> face_quadrature_formula(2);
    const unsigned int n_face_q_points = face_quadrature_formula.size();
    FEFaceValues<dim> fe_face_values (fe, face_quadrature_formula,
                                      update_values         | update_quadrature_points  | update_jacobians |
                                      update_normal_vectors | update_JxW_values);
    std::vector<double>			 		recharge_values(n_face_q_points);
    std::vector<Point<dim>> quad_points;

    unsigned int topfaceid = GeometryInfo<dim>::faces_per_cell-1;

    typename DoFHandler<dim>::active_cell_iterator
    cell = dof_handler.begin_active(),
    endc = dof_handler.end();
    for (; cell!=endc; ++cell){
        if (cell->is_locally_owned()){
            if(cell->face(topfaceid)->at_boundary()){
                fe_face_values.reinit (cell, topfaceid);
                quad_points = fe_face_values.get_quadrature_points();
                RCH_function.value_list(quad_points, recharge_values);
                for (unsigned int i = 0; i < recharge_values.size(); ++i){
                    rch_stream << quad_points[i] << " " << recharge_values[i]*1000 << std::endl;
                }
            }
        }
    }
    rch_stream.close();
}

template<int dim>
void NPSAT<dim>::printElementConnectivity() {

    const std::string grph_filename = (AQProps.Dirs.output + AQProps.sim_prefix + "_" +
                                      Utilities::int_to_string(my_rank,4) + ".grph");
    pcout << "Printing Element Connectivity in: " <<  (AQProps.Dirs.output + AQProps.sim_prefix + "xxxx.grph") << std::endl;

    std::ofstream grph_stream;
    grph_stream.open(grph_filename);

    std::map<dealii::CellId, std::vector<dealii::CellId> > ElementMap;
    std::vector<typename DoFHandler<dim>::active_cell_iterator> neighborCells;
    std::vector<dealii::CellId> neighborCellsIDS;
    std::map<dealii::CellId, int> neighborCellsIDSmap;
    std::map<dealii::CellId, int>::iterator neighIt;

    std::vector<unsigned int> cell_dof_indices (fe.dofs_per_cell);
    std::vector<unsigned int> other_cell_dof_indices (fe.dofs_per_cell);
    typename DoFHandler<dim>::active_cell_iterator adjacent_cell, child_of_neighbor;
    std::map<int, int> cell_dof_indices_map;
    std::map<int, int>::iterator it;

    for(const auto &cell : dof_handler.active_cell_iterators()){
        if (cell->is_locally_owned()){
            neighborCellsIDS.clear();
            neighborCellsIDSmap.clear();
            neighborCells.clear();
            cell_dof_indices_map.clear();
            int idx = 0;

            //std::cout << "------------------------------------------------------" << std::endl;
            //print_cell_coords<dim>(cell);

            neighborCells.clear();
            cell->get_dof_indices (cell_dof_indices);
            for (unsigned int i = 0; i < cell_dof_indices.size(); ++ i){
                cell_dof_indices_map.insert(std::pair<int,int>(cell_dof_indices[i],i));
            }

            //loop through the cells that touch the faces of this cell
            for (unsigned int iface = 0; iface < GeometryInfo<dim>::faces_per_cell; ++iface){
                //If the i face of this  cell is at boundary then the neighbor
                // does not exist
                if (cell->at_boundary(iface))
                    continue;
                if (!cell->neighbor(iface)->active()){
                    // if the neighbor cell is not active then it has children
                    for (unsigned int ichild = 0; ichild < cell->neighbor(iface)->n_children(); ++ichild){
                        // If the child has also children this means that the children
                        // of this child are two levels apart from the original cell
                        // therefore these children can not be adjacent to the original cell.
                        if (!cell->neighbor(iface)->child(ichild)->active())
                            continue;
                        if (cell->neighbor(iface)->child(ichild)->is_artificial())
                            continue;

                        child_of_neighbor = cell->neighbor(iface)->child(ichild);
                        for (unsigned int j = 0; j < GeometryInfo<dim>::faces_per_cell; ++j){
                            if (child_of_neighbor->at_boundary(j))
                                continue;
                            if (!child_of_neighbor->neighbor(j)->active())
                                continue;
                            if (child_of_neighbor->neighbor(j)->is_artificial())
                                continue;

                            if (child_of_neighbor->neighbor(j)->id() == cell->id()){
                                //print_cell_coords<dim>(child_of_neighbor);
                                neighborCells.push_back(child_of_neighbor);
                                neighborCellsIDS.push_back(child_of_neighbor->id());
                                neighborCellsIDSmap.insert(std::pair<dealii::CellId, int>(child_of_neighbor->id(),idx++));
                                break;
                            }
                        }
                    }
                }
                else{
                    if (cell->neighbor(iface)->is_artificial())
                        continue;
                    //print_cell_coords<dim>(cell->neighbor(i));
                    neighborCells.push_back(cell->neighbor(iface));
                    neighborCellsIDS.push_back(cell->neighbor(iface)->id());
                    neighborCellsIDSmap.insert(std::pair<dealii::CellId, int>(cell->neighbor(iface)->id(),idx++));
                }
            }

            // Now loop through this cell's neighbors and find if there is any neighbor
            // has common node ids with this cell
            std::vector<typename DoFHandler<dim>::active_cell_iterator> neighborCells1;
            for (unsigned int ineigh = 0; ineigh < neighborCells.size(); ++ineigh){
                // loop through the neighbor faces
                for (unsigned int iface = 0; iface < GeometryInfo<dim>::faces_per_cell; ++iface){
                    if (neighborCells[ineigh]->at_boundary(iface))
                        continue;
                    if (!neighborCells[ineigh]->neighbor(iface)->active()){
                        // if the neighbor cell is not active then it has children
                        for (unsigned int ichild = 0; ichild < neighborCells[ineigh]->neighbor(iface)->n_children(); ++ichild){
                            if (!neighborCells[ineigh]->neighbor(iface)->child(ichild)->active())
                                continue;
                            if (neighborCells[ineigh]->neighbor(iface)->child(ichild)->is_artificial())
                                continue;

                            child_of_neighbor = neighborCells[ineigh]->neighbor(iface)->child(ichild);
                            if (cell->id() == child_of_neighbor->id())
                                continue;
                            neighIt = neighborCellsIDSmap.find(child_of_neighbor->id());
                            if (neighIt != neighborCellsIDSmap.end())
                                continue;
                            child_of_neighbor->get_dof_indices (other_cell_dof_indices);
                            for (unsigned int i = 0; i < other_cell_dof_indices.size(); ++ i){
                                it = cell_dof_indices_map.find(other_cell_dof_indices[i]);
                                if (it != cell_dof_indices_map.end()){
                                    //print_cell_coords<dim>(child_of_neighbor);
                                    neighborCells1.push_back(child_of_neighbor);
                                    neighborCellsIDS.push_back(child_of_neighbor->id());
                                    neighborCellsIDSmap.insert(std::pair<dealii::CellId, int>(child_of_neighbor->id(),idx++));
                                    break;
                                }
                            }
                        }
                    }
                    else{
                        if (neighborCells[ineigh]->neighbor(iface)->is_artificial())
                            continue;

                        if (cell->id() == neighborCells[ineigh]->neighbor(iface)->id())
                            continue;
                        neighIt = neighborCellsIDSmap.find(neighborCells[ineigh]->neighbor(iface)->id());
                        if (neighIt != neighborCellsIDSmap.end())
                            continue;
                        neighborCells[ineigh]->neighbor(iface)->get_dof_indices (other_cell_dof_indices);
                        for (unsigned int i = 0; i < other_cell_dof_indices.size(); ++ i){
                            it = cell_dof_indices_map.find(other_cell_dof_indices[i]);
                            if (it != cell_dof_indices_map.end()){
                                //print_cell_coords<dim>(neighborCells[ineigh]->neighbor(iface));
                                neighborCells1.push_back(neighborCells[ineigh]->neighbor(iface));
                                neighborCellsIDS.push_back(neighborCells[ineigh]->neighbor(iface)->id());
                                neighborCellsIDSmap.insert(std::pair<dealii::CellId, int>(neighborCells[ineigh]->neighbor(iface)->id(),idx++));
                                break;
                            }
                        }
                    }
                }
            }

            // loop through the neighbors of the neighbors to get the elements that touch the corners
            for (unsigned int ineigh = 0; ineigh < neighborCells1.size(); ++ineigh){
                // loop through the neighbor faces
                for (unsigned int iface = 0; iface < GeometryInfo<dim>::faces_per_cell; ++iface){
                    if (neighborCells1[ineigh]->at_boundary(iface))
                        continue;
                    if (!neighborCells1[ineigh]->neighbor(iface)->active()){
                        // if the neighbor cell is not active then it has children
                        for (unsigned int ichild = 0; ichild < neighborCells1[ineigh]->neighbor(iface)->n_children(); ++ichild){
                            if (!neighborCells1[ineigh]->neighbor(iface)->child(ichild)->active())
                                continue;
                            if (neighborCells1[ineigh]->neighbor(iface)->child(ichild)->is_artificial())
                                continue;

                            child_of_neighbor = neighborCells1[ineigh]->neighbor(iface)->child(ichild);
                            if (cell->id() == child_of_neighbor->id())
                                continue;
                            neighIt = neighborCellsIDSmap.find(child_of_neighbor->id());
                            if (neighIt != neighborCellsIDSmap.end())
                                continue;
                            child_of_neighbor->get_dof_indices (other_cell_dof_indices);
                            for (unsigned int i = 0; i < other_cell_dof_indices.size(); ++ i){
                                it = cell_dof_indices_map.find(other_cell_dof_indices[i]);
                                if (it != cell_dof_indices_map.end()){
                                    //print_cell_coords<dim>(child_of_neighbor);
                                    //neighborCells1.push_back(child_of_neighbor);
                                    neighborCellsIDS.push_back(child_of_neighbor->id());
                                    neighborCellsIDSmap.insert(std::pair<dealii::CellId, int>(child_of_neighbor->id(),idx++));
                                    break;
                                }
                            }
                        }
                    }
                    else{
                        if (neighborCells1[ineigh]->neighbor(iface)->is_artificial())
                            continue;

                        if (cell->id() == neighborCells1[ineigh]->neighbor(iface)->id())
                            continue;
                        neighIt = neighborCellsIDSmap.find(neighborCells1[ineigh]->neighbor(iface)->id());
                        if (neighIt != neighborCellsIDSmap.end())
                            continue;
                        neighborCells1[ineigh]->neighbor(iface)->get_dof_indices (other_cell_dof_indices);
                        for (unsigned int i = 0; i < other_cell_dof_indices.size(); ++ i){
                            it = cell_dof_indices_map.find(other_cell_dof_indices[i]);
                            if (it != cell_dof_indices_map.end()){
                                //print_cell_coords<dim>(neighborCells1[ineigh]->neighbor(iface));
                                //neighborCells1.push_back(neighborCells[ineigh]->neighbor(iface));
                                neighborCellsIDS.push_back(neighborCells1[ineigh]->neighbor(iface)->id());
                                neighborCellsIDSmap.insert(std::pair<dealii::CellId, int>(neighborCells1[ineigh]->neighbor(iface)->id(),idx++));
                                break;
                            }
                        }
                    }
                }
            }
            Point<dim> center = cell->center();
            grph_stream << std::setprecision(2) << std::fixed << center[0] << " " << center[1] << " " << center[2] << " "
                        <<  neighborCellsIDSmap.size() << " " << cell->id().to_string() << " ";
            for (neighIt = neighborCellsIDSmap.begin(); neighIt != neighborCellsIDSmap.end(); ++ neighIt){
                grph_stream << neighIt->first.to_string() << " ";
            }
            grph_stream << std::endl;
        }
    }
    grph_stream.close();
}



#endif // NPSAT_H
