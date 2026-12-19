#ifndef USER_INPUT_H
#include "BC/ghb_bc.h"
#include "neumann_boundary.h"
#define USER_INPUT_H

// see https://stackoverflow.com/questions/35007134/c-boost-undefined-reference-to-boostfilesystemdetailcopy-file
//#define BOOST_NO_CXX11_SCOPED_ENUMS
//#include <boost/filesystem.hpp>
//#undef BOOST_NO_CXX11_SCOPED_ENUMS
//#include <boost/filesystem/operations.hpp>
//#include <boost/filesystem/path.hpp>

#include <deal.II/base/mpi.h>
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/utilities.h>


#include <iostream>
#include <fstream>
#include <list>
#include <sys/stat.h>

#include "dsimstructs.h"
#include "flow_options.h"
#include "helper_functions.h"
//#include "cgal_functions.h"

using namespace dealii;

//===================================================
// DECLARATIONS
//===================================================


/*!
 * \brief The CL_arguments class provides the functionality to read the Command line user inputs
 *
 * Typically the program starts by typing ./npsat3d -p inputfile.
 * This class is responsible to read the user input.
 */
template<int dim>
class CL_arguments{
public:
    //! The is the constructor. Besides basic initialization code sets CL_arguments#dim equal 3
    CL_arguments(/*ine_Tree   stream_tree_in*/);

    /*!
    * \brief parse_command_line reads the command line user input
    *
    * Current availale options are
    * - -p <input_file>
    * - -h displays help options
    */
    bool parse_command_line(const int argc, char *const *argv);

    //! Prints a message
    void print_usage_message();

    //! Reads the parameter file.
    bool read_param_file(AquiferProperties<dim>&  AQprop);

    //! Returns the dimension of the problem
    int get_dim();

    //! returns the user input file name
    std::string get_param_file_name();

    //! Returns the number of processor that the NPSAT was solved during construction phase
    int get_np();

    //! Returns the number of chunks that the streamlines have been divided during the contruction phase
    int get_nSc();

    //! A struct that holds all the aquifer properties needed for the simulation
    //AquiferProperties<dim>   AQprop;

    //void Debug_Prop();

    bool do_gather;
    bool validate_only = false;
    bool print_config = false;
    bool ini_input = false;
    bool read_ini_file(AquiferProperties<dim>& AQprop);
    struct ModelFiles {
        std::string top, bottom, kx, ky, kz, porosity, recharge, wells, streams;
    };
    template<class Reader> bool read_options(AquiferProperties<dim>& aq, Reader &prm, ModelFiles &files);
    bool read_model_files(AquiferProperties<dim>& aq, const ModelFiles &files);
    void read_ini_data(AquiferProperties<dim>& aq, npsat_input::FlowOptions &options);
    void print_selected_config(const AquiferProperties<dim>& aq, const npsat_input::FlowOptions &options,
                               const npsat_flow::DirichletBoundary<dim>& boundary);

    //! This is a vector that holds the entity ids to gather via the gather process
    std::vector<int> EntityIDs;

private:
    //! This is the typical MPI communicator
    MPI_Comm                                  mpi_communicator;

    //! This is used to print the output only on one processor
    ConditionalOStream                        pcout;

    // //! Dimension of the problem. Currently only 3D is used
    //int dim;

    //! A variable to store the name of the input file
    std::string param_file;

    //! This is the number of processors that the NPSAT problem was solved.

    /*!
     * \brief nproc_solve is the number of processors that the NPSAT problem was solved.
     *
     * This parameter is used only when we gather the streamlines
     */
    int nproc_solve;

    /*!
     * \brief nStreamlineChunks specifies in how many chunks the streamlines have been divided in particle
     * tracking during the construction phase of the NPSAT
     */
    int nStreamlineChunks;

    //! This is the user input argument for the -e option
    std::string entity_arg;

    //! Reads the Entities that will be gathered in the gather process
    //! THe format is the following:
    //! Nentities
    //! id1
    //! id2
    //! ... repeat Nentities times
    bool get_entity_ids_from_file(std::string filename);

    //! This is the typical deal parameter handler
    ParameterHandler                    prm;

    //! This method declares the parameters. Any new parameter should be added here.
    void declare_parameters();

    //!This is the directory where all the input files are.
    std::string input_dir;

    //!This is the directory where all the output files will be saved
    std::string output_dir;
};


//===================================================
// IMPLEMENTATION
//===================================================
template<int dim>
CL_arguments<dim>::CL_arguments()
    :
    mpi_communicator (MPI_COMM_WORLD),
    pcout(std::cout,(Utilities::MPI::this_mpi_process(mpi_communicator) == 0))
{
    declare_parameters();
}
template<int dim>
bool CL_arguments<dim>::parse_command_line(const int argc, char *const *argv){
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "-c" || std::string(argv[i]) == "--config" ||
            std::string(argv[i]).find("--config=") == 0 || std::string(argv[i]) == "--help-config" ||
            std::string(argv[i]) == "--validate-only" || std::string(argv[i]) == "--print-config")
            ini_input = true;
    if (ini_input) {
        namespace po = boost::program_options;
        po::options_description command("FEM flow options");
        command.add_options()
            ("config,c", po::value<std::string>(), "INI configuration file")
            ("validate-only", po::bool_switch(&validate_only), "Read and validate data without solving")
            ("print-config", po::bool_switch(&print_config), "Print canonical options and selected inputs")
            ("help-config", "Print INI schema");
        po::variables_map options;
        po::store(po::parse_command_line(argc, argv, command), options);
        po::notify(options);
        do_gather = false;
        if (options.count("help-config")) {
            npsat_input::FlowOptions schema;
            pcout << command << '\n' << schema.schema << std::endl;
            return false;
        }
        npsat_input::require(options.count("config") != 0, "Use -c config.ini");
        param_file = options["config"].as<std::string>();
        return true;
    }

    bool out = false;
    // The number of input arguments has to be at least two since they are pairs
    if (argc < 2){
        print_usage_message();
    }else{
        std::list<std::string> args;
        for (int i = 1; i < argc; ++i)
            args.push_back(argv[i]);

        do_gather = false;
        while (args.size()){
            if (args.front() == "-p"){
                args.pop_front();
                if (args.size() == 0){
                    // produce some error
                    std::cerr << "Error: flag '-p' must be followed by the "
                              << "name of a parameter file."
                              << std::endl;
                }
                else{
                    param_file = args.front();
                    args.pop_front();
                    out = true;
                }
            }
            else if (args.front() == "-g"){
                do_gather = true;
                args.pop_front();
                if (args.size() == 0){
                    do_gather = false;
                    std::cerr << "Error: flag '-g' must be followed by the "
                              << "# of processors used during the simulation."
                              << "and the number of chunks."
                              << std::endl;
                    out = false;
                }
                else{
                    bool tf = is_input_a_scalar(args.front());
                    if (tf){
                        nproc_solve = dealii::Utilities::string_to_int(args.front());
                    }
                    else{
                        do_gather = false;
                        std::cerr << " -g option expects two integers" << std::endl;
                        out = false;
                    }
                    args.pop_front();
                    tf = is_input_a_scalar(args.front());
                    if (tf){
                        nStreamlineChunks = dealii::Utilities::string_to_int(args.front());
                    }
                    else{
                        do_gather = false;
                        std::cerr << " -g option expects two integers" << std::endl;
                        out = false;
                    }
                    args.pop_front();
                }
            }
            else if (args.front() == "-e"){
                args.pop_front();
                if (args.size() == 0){
                    std::cerr << "Error: flag '-e' must be followed by the "
                              << "number of entities or a file with the entity ids."
                              << std::endl;
                    out = false;
                }
                else{
                    entity_arg = args.front();
                    args.pop_front();
                }

            }
            else if (args.front() == "-h"){
                args.pop_front();
                print_usage_message();
            }
            else {
                args.pop_front();
            }
        }
    }
    return out;
}

template<int dim>
void CL_arguments<dim>::print_usage_message(){
    static const char *message
        =
          "\n"
          "NPSAT simulation.\n"
          "\n"
          "Usage:\n"
          "    ./npsat [-p parameter_file] Simulation input file \n"
          "            [-h] creates a template input file\n"
          "            [-g Nproc Nchunks] Gather particles from a run with Nproc processors\n"
          "                                where the particle tracking has been split into Nchunks\n"
          "                       (The parameter file is also required. You have to provide\n"
          "                        -p and -g options to gather particles)\n"
          "\n"
          "The input file has the following format and allows the following\n"
          "values (you can cut and paste this and use it for your own parameter\n"
          "file):\n"
          "\n";
      pcout << message;

      prm.print_parameters(pcout.get_stream(),ParameterHandler::Text);
}


template<int dim>
void CL_arguments<dim>::declare_parameters(){

    //+++++++++++++++++++++++++++++++++++++++++
    // WORKSPACE DIRECTORIES
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("A. Workspace directories ============================");
    {
        prm.declare_entry ("a Input directory", "",Patterns::Anything(),
                           "a----------------------------------\n"
                           "The directory with all input data. \n"
                           "All input data must be relative to this directory.");

        prm.declare_entry ("b Output directory", "",Patterns::Anything(),
                           "b----------------------------------\n"
                           "The directory where all output data will be saved.");
    }
    prm.leave_subsection();


    //+++++++++++++++++++++++++++++++++++++++++
    // GEOMETRY
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("B. Geometry  ========================================");
    {
        prm.declare_entry("a Geometry Type","BOX", Patterns::Anything(),
                          "a----------------------------------\n"
                          "Geometry Type. Valid entries are ""BOX"" and ""FILE""");

        prm.enter_subsection("A. Case BOX =---=---=---=---=---=---=---=---=---=");
        {
            prm.declare_entry("a XYZ dimensions", "5000,5000,300", Patterns::List(Patterns::Double(1,1000000),3,3,","),
                              "a----------------------------------\n"
                              "The length of the aquifer along the X Y Z directions.\n"
                              "In case of 2D the 3rd element is ignored but it should be present.\n"
                              "This is valid for BOX geometry type");

            prm.declare_entry("b Left lower point","0,0,0", Patterns::List(Patterns::Double(-1000000,1000000),3,3,","),
                              "b----------------------------------\n"
                              "case BOX:\n"
                              "The coordinates of the left lower point of the domain.\n"
                              "In case of 2D the 3rd element is ignored but it should be present.\n"
                              "This is valid for BOX geometry type");
        }
        prm.leave_subsection();

        prm.enter_subsection("B. Case FILE =---=---=---=---=---=---=---=---=---");
        {
            prm.declare_entry ("a Input mesh file", "",Patterns::Anything(),
                               "a----------------------------------\n"
                               "If the geometry type is FILE specify the file name\n"
                               "that contains the initial mesh.\n If the type is box this is ignored.");

            prm.declare_entry ("b Relative elevation file", "",Patterns::Anything(),
                               "b----------------------------------\n"
                               "Specify the relative layer elevation\n"
                               "This overwrites the Nxyz option of discretization.\n If the type is box this is ignored.");
        }
        prm.leave_subsection();

        prm.enter_subsection("C. Common parameters =---=---=---=---=---=---=---");
        {
            prm.declare_entry ("a Top elevation function", "",Patterns::Anything(),
                               "a----------------------------------\n"
                               "Top elevation interpolation master file\n"
                               "relative to the input directory");

            prm.declare_entry ("b Bottom elevation function", "",Patterns::Anything(),
                               "b----------------------------------\n"
                               "Bottom elevation interpolation master file\n"
                               "relative to the input directory");

            prm.declare_entry("c x-y threshold", "0.1", Patterns::Double(0,10000),
                              "c----------------------------------\n"
                              "Threshold value along the horizontal plane");

            prm.declare_entry("d z threshold", "0.01", Patterns::Double(0,10000),
                              "d----------------------------------\n"
                              "Threshold value the vertical plane");

            prm.declare_entry("e Power for top", "3", Patterns::Double(1,5),
                              "e----------------------------------\n"
                              "Power parameter for top IDW interpolation");

            prm.declare_entry("f Radius for top", "1000", Patterns::Double(0.01,50000),
                              "f----------------------------------\n"
                              "Radius parameter for top IDW interpolation");

            prm.declare_entry("g Power for bottom", "3", Patterns::Double(1,5),
                              "g----------------------------------\n"
                              "Power parameter for bottom IDW interpolation");

            prm.declare_entry("h Radius for bottom", "1000", Patterns::Double(0.01,50000),
                              "h----------------------------------\n"
                              "Radius parameter for bottom IDW interpolation");
        }
        prm.leave_subsection();
    }
    prm.leave_subsection();

    //+++++++++++++++++++++++++++++++++++++++++
    // DISCRETIZATION PARAMETERS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("C. Discretization ===================================");
    {
        prm.declare_entry("a Nxyz","10,10,3", Patterns::List(Patterns::Integer(1,1000),3,3,","),
                          "a----------------------------------\n"
                          "The number of cells along the x, y, z directions, in that order.\n"
                          "In case of 2D the 3rd element is ignored but it should be present.");

        prm.declare_entry("b Vertical discretization", "", Patterns::Anything(),
                          "b----------------------------------\n"
                          "A list of numbers between 0 and 1 that correspond\n"
                          "to the vertical distribution of layers separated by (,).\n"
                          "This parameter, if present, overrides the 3rd or 2nd element of the Nxyz\n"
                          "in 3D or 2D respectively");

        prm.declare_entry("c Initial Refinement", "0", Patterns::Integer(0,20),
                          "c----------------------------------\n"
                          "The number of initial refinements");

        prm.declare_entry("d Well Refinement", "0", Patterns::Integer(0,20),
                          "d----------------------------------\n"
                          "The number of initial refinements around the wells");

        prm.declare_entry("e Stream Refinement", "0", Patterns::Integer(0,20),
                          "e----------------------------------\n"
                          "The number of initial refinements around the Streams");

        prm.declare_entry("f Top Refinement", "0", Patterns::Integer(0,20),
                          "f----------------------------------\n"
                          "The number of initial refinements on the top (water table)");

        prm.declare_entry("g Remaining Boundaries Refinement", "0", Patterns::Integer(0,20),
                          "g----------------------------------\n"
                          "The number of initial refinements for the remaining boundaries");

    }
    prm.leave_subsection();


    //+++++++++++++++++++++++++++++++++++++++++
    // BOUNDARY CONDITIONS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("D. Boundary Conditions ==============================");
    {
        prm.declare_entry ("a Dirichlet file name", "",Patterns::Anything(),
                           "a----------------------------------\n"
                           "The name file of multiple files separated by ; \n"
                           "with the constant head boundary conditions");

    }
    prm.leave_subsection();

    //+++++++++++++++++++++++++++++++++++++++++
    // AQUIFER PROPERTIES
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("E Aquifer Properties ================================");
    {
        prm.declare_entry ("a Hydraulic Conductivity KX", "",Patterns::Anything(),
                           "a----------------------------------\n"
                           "Hydraulic conductivity along the x direction.\n"
                           "Specify an interpolation master file relative to the input directory");

        prm.declare_entry ("b Hydraulic Conductivity KY", "",Patterns::Anything(),
                           "b----------------------------------\n"
                           "Hydraulic conductivity along the y direction.\n"
                           "Specify an interpolation master file relative to the input directory\n"
                           "If KY == KX leave this empty. In 2D this is ignored");

        prm.declare_entry ("c Hydraulic Conductivity KZ", "",Patterns::Anything(),
                           "c----------------------------------\n"
                           "Hydraulic conductivity along the z direction.\n"
                           "Specify an interpolation master file relative to the input directory\n"
                           "If KZ == KX leave this empty. In 2D this corresponds to the vertical K");

        prm.declare_entry("d Porosity", "", Patterns::Anything(),
                          "d----------------------------------\n"
                          "Porosity. This is used during particle tracking\n"
                          "Interpolation master file relative to the input directory");
    }
    prm.leave_subsection();

    //+++++++++++++++++++++++++++++++++++++++++
    // SOURCES & SINKS PARAMETERS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("F. Sources & Sinks ==================================");
    {
        prm.declare_entry ("a Groundwater recharge", "",Patterns::Anything(),
                           "a----------------------------------\n"
                           "Groundwater recharche function\n"
                           "Specify an interpolation master file relative to the input directory");

        prm.declare_entry ("b Stream recharge", "",Patterns::Anything(),
                           "b----------------------------------\n"
                           "Stream network\n"
                           "The name of a file that defines the streams and the rates");

        prm.declare_entry ("c Wells", "",Patterns::Anything(),
                           "c----------------------------------\n"
                           "Well network\n"
                           "The name of a file with the well information");

        prm.declare_entry ("d Neumann Conditions", "",Patterns::Anything(),
                           "d----------------------------------\n"
                           "Neumann Conditions\n"
                           "The name of a file with additional boundary flows");

        prm.declare_entry("e Recharge multiplier", "1", Patterns::Double(0,10000),
                          "e----------------------------------\n"
                          "Multiplier for groundwater recharge");

        prm.declare_entry("f Well multiplier", "1", Patterns::Double(0,10000),
                          "f----------------------------------\n"
                          "Multiplier for groundwater pumping");

        prm.declare_entry("g Stream multiplier", "1", Patterns::Double(0,10000),
                          "g----------------------------------\n"
                          "Multiplier for stream leackage");
    }
    prm.leave_subsection();


    //+++++++++++++++++++++++++++++++++++++++++
    // SOLVER PARAMETERS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("G. Solver parameters ================================");{
        prm.declare_entry("a Nonlinear iterations", "10", Patterns::Integer(0,30),
                          "a----------------------------------\n"
                          "Number of nonlinear iterations for solving the unconfined problem\n"
                          "The refinement will occur during the N Max refinements iterations.");

        prm.declare_entry("b Solver tolerance", "1e-8", Patterns::Double(0,5000),
                          "b----------------------------------\n"
                          "Tolerance of solver");

        prm.declare_entry("c Max iterations", "1000", Patterns::Integer(100,50000),
                          "c----------------------------------\n"
                          "Number of maximum solver iterations");

        prm.declare_entry("d Output details", "0", Patterns::Integer(0,2),
                          "d----------------------------------\n"
                          "If 1 displays details about the ML solver");
    }
    prm.leave_subsection();


    //+++++++++++++++++++++++++++++++++++++++++
    // REFINEMENT PARAMETERS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("H. Refinement Parameters ============================");
    {
        prm.declare_entry("a Max refinements iterations", "0", Patterns::Integer(0,30),
                          "a----------------------------------\n"
                          "Deprecated: must be zero; topology is prepared before the solve");

        prm.declare_entry("b Top fraction", "0.15", Patterns::Double(0,1),
                          "b----------------------------------\n"
                          "Top refinement fraction\n"
                          "This defines the percentage of cells to be refined");

        prm.declare_entry("c Bottom fraction", "0.01", Patterns::Double(0,1),
                          "c----------------------------------\n"
                          "Bottom refinement fraction\n"
                          "This defines the percentage of cells to be coarsen");

        prm.declare_entry("d Minimum element size", "1.0", Patterns::Double(0.1,1000),
                          "d----------------------------------\n"
                          "Minimum element size. Cells with lower diameter\n"
                          "will not be further refined. This should be greater than the\n"
                          "thresholds in the geometry subsection");
    }
    prm.leave_subsection();

    //+++++++++++++++++++++++++++++++++++++++++
    // PARTICLE TRACKING PARAMETERS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("I. Particle tracking ================================");
    {
        prm.declare_entry("a Enable particle tracking","1", Patterns::Integer(0,1),
                          "a----------------------------------\n"
                          "Set to 0 to deactivate particle tracking. Default is 1");

        prm.enter_subsection("A. Configuration =---=---=---=---=---=---=---=---=");
        {
            prm.declare_entry("a Tracking method", "3", Patterns::Integer(1,3),
                              "a----------------------------------\n"
                              "1-> Euler, 2->RK2, 3->RK4");

            prm.declare_entry("b Step size", "6", Patterns::Double(1,100),
                              "b----------------------------------\n"
                              "The actual step size for each cell is calculated by dividing\n "
                              "the diameter of each cell with this number.\n"
                              "Essensially this number indicates the average number of steps\n"
                              "of the algorithm within a cell");

            prm.declare_entry("c Stuck iterations", "50", Patterns::Integer(0,1000),
                              "c----------------------------------\n"
                              "If the streamline has not been expanded for N consecutive\n"
                              "iterations, then stop tracing this particle");

            prm.declare_entry("d Streamline iterations", "1000", Patterns::Integer(0,10000),
                              "d----------------------------------\n"
                              "The maximum number of steps per streamline");

            prm.declare_entry("e Outer iterations", "100", Patterns::Integer(0,1000),
                              "e----------------------------------\n"
                              "The number of times that processors are allowed to exchange particles.\n"
                              "This will prevent cases where a particle moves back and forth between processors");

            prm.declare_entry("f Search iterations", "3", Patterns::Integer(1,10),
                              "f----------------------------------\n"
                              "How many neighbor to search for the next point if the point has left the current cell."
                              "The default is a good choice.");

            prm.declare_entry("g N Particles in parallel", "5000", Patterns::Integer(1,10000),
                              "g----------------------------------\n"
                              "The maximum number of particles that is allowed to run in parallel\n"
                              "Higher values will result more idle processing times\n"
                              "Lower values generate more output files");
        }
        prm.leave_subsection();


        prm.enter_subsection("B. Initial particle locations =---=---=---=---=---=");
        {
            prm.declare_entry ("a Particles from file", "",Patterns::Anything(),
                               "a----------------------------------\n"
                               "Read the initial particle locations from file with the following format. \n"
                               "Nparticles \n"
                               "ID X Y Z");

            prm.declare_entry("b Trace wells","1", Patterns::Integer(0,1),
                              "b----------------------------------\n"
                              "This option will generate initial paricles around the wells\n"
                              "using the options below, and trace them.\n"
                              "Set 0 to deactivate well tracing");

            prm.declare_entry("c Layers per well", "25", Patterns::Integer(1,500),
                              "c----------------------------------\n"
                              "The number of layers that the particles will be distributed around the well");

            prm.declare_entry("d Particles per layer(well)", "4", Patterns::Integer(1,100),
                              "d----------------------------------\n"
                              "The number of particles per layers for the wells");

            prm.declare_entry("e Distance from well", "50.0", Patterns::Double(1,1000),
                              "e----------------------------------\n"
                              "The distance from well that the particles will be releazed");

            prm.declare_entry("f Well Distribution type", "", Patterns::Anything(),
                              "f----------------------------------\n"
                              "This is one of the following:\n"
                              "LAYERED SPIRAL LAYROT");
        }
        prm.leave_subsection();


        prm.enter_subsection("C. Particle Output configuration =---=---=---=---=---=");
        {
            prm.declare_entry("a Particles Prefix", "", Patterns::Anything(),
                              "a----------------------------------\n"
                              "Particles Prefix is a keyword that is used when printing the various\n"
                              "particle related output files. This is required if particle is enabled");

            prm.declare_entry("b Simplify threshold", "5.5", Patterns::Double(0,100),
                              "b----------------------------------\n"
                              "Simplification threshold used for plotting");

            prm.declare_entry("c Print entity frequency", "1", Patterns::Integer(0,1000),
                              "c----------------------------------\n"
                              "This will print the streamlines every N Entities (e.g. every 10 wells)");

            prm.declare_entry("d Print streamline frequency", "1", Patterns::Integer(0,1000),
                              "d----------------------------------\n"
                              "For each Entity will print every N streamlines");
        }
        prm.leave_subsection();
    }
    prm.leave_subsection ();

    //+++++++++++++++++++++++++++++++++++++++++
    // OUTPUT PARAMETERS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("J. Output Parameters ================================");
    {
        prm.declare_entry("a Prefix", "", Patterns::Anything(),
                          "a----------------------------------\n"
                          "Prefix is a keyword that is used when printing the various\n"
                          "output files");

        prm.enter_subsection("A. Load/Save options =---=---=---=---=---=---=");
        {
            prm.declare_entry("a Savix", "sol", Patterns::Anything(),
                              "a----------------------------------\n"
                              "Savix is a keyword that is appended to Prefix when\n"
                              "Save or load solution option is enabled.");

            prm.declare_entry("b Save Solution", "0", Patterns::Integer(0,2),
                              "b----------------------------------\n"
                              "Saves the flow solution. The filename consists of\n"
                              "The Prefix and the Savix + _sol.npsat\n"
                              "This overwrites the load option");

            prm.declare_entry("c Load Solution", "0", Patterns::Integer(0,2),
                              "c----------------------------------\n"
                              "Loads an existing flow solution.");

            prm.declare_entry("d Print solution vtk", "0", Patterns::Integer(0,2),
                              "d----------------------------------\n"
                              "Prints the solution every iteration\n"
                              "The file name is Prefix + ....*vtu");

            prm.declare_entry("e Print velocity field cloud", "0", Patterns::Integer(0,2),
                              "e----------------------------------\n"
                              "Prints the velocity field cloud\n"
                              "The file name is Prefix + proc.vel");

            prm.declare_entry("f Print dependency graph for cloud", "0", Patterns::Integer(0,2),
                              "f----------------------------------\n"
                              "It is used only if the print velocity is 1\n"
                              "The file name is Prefix + proc.grph");

            prm.declare_entry("g Velocity multiplier", "10000", Patterns::Double(1,1000000000),
                              "g----------------------------------\n"
                              "Multiplier coefficient to increase the printed velocity precision");

            prm.declare_entry("h Print Boundary conditions", "0", Patterns::Integer(0,2),
                              "h----------------------------------\n"
                              "Prints the constant head boundary condition polygons\n"
                              "The file name is Prefix + proc.vel");

            prm.declare_entry("i Print Average Velocity", "0", Patterns::Integer(0,2),
                              "i----------------------------------\n"
                              "Prints the average velocity field\n"
                              "The file name is Prefix + AvVelField + proc.vel");

            prm.declare_entry("j Print GW Recharge", "0", Patterns::Integer(0,2),
                              "j----------------------------------\n"
                              "Prints the groundwater recharge as point cloud\n"
                              "The file name is Prefix + proc.rch");
        }
        prm.leave_subsection();


        prm.enter_subsection("B. Debug options =---=---=---=---=---=---=");
        {
            prm.declare_entry("a Print initial mesh", "0", Patterns::Integer(0,2),
                              "a----------------------------------\n"
                              "Prints the initial mesh after refinement or after loading.\n"
                              "The file name is Prefix + _init_mesh.vtk");

            prm.declare_entry("b Print free surface point cloud", "0", Patterns::Integer(0,2),
                              "b----------------------------------\n"
                              "Prints the coordinates of the free surface vertices.\n"
                              "The file name is Prefix + top + iter + proc.xyz");


            prm.declare_entry("c Domain Scale X", "1000", Patterns::Double(0,10000),
                              "c----------------------------------\n"
                              "This should be roughly equal to the maximum dimension\n"
                              "along the X Y. (This was used during early development).");

            prm.declare_entry("d Domain Scale Z", "500", Patterns::Double(0,10000),
                              "d----------------------------------\n"
                              "This should be roughly equal to the maximum dimension\n"
                              "along the Z. (This was used during early development)");
        }
        prm.leave_subsection();
    }
    prm.leave_subsection();
}

template<int dim>
bool CL_arguments<dim>::read_param_file(AquiferProperties<dim>&  AQprop){
    if (ini_input) return read_ini_file(AQprop);

    std::ifstream f(param_file.c_str());
    if (!f.good())
        return false;

    AQprop.main_param_file = param_file;

    prm.parse_input(param_file);
    ModelFiles files;
    return read_options(AQprop, prm, files) && read_model_files(AQprop, files);
}

template<int dim>
template<class Reader>
bool CL_arguments<dim>::read_options(AquiferProperties<dim>& AQprop, Reader &prm, ModelFiles &files) {
    // Map scalar values and remember the physical filenames. File I/O is
    // performed after this stage, using the initialized model parameters.



    //+++++++++++++++++++++++++++++++++++++++++
    // WORKSPACE DIRECTORIES
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("A. Workspace directories ============================");
    {
        input_dir = prm.get("a Input directory");
        output_dir = prm.get("b Output directory");

        append_slash(input_dir);
        //if (boost::filesystem::exists(input_dir.c_str())){
        //    boost::filesystem::current_path(input_dir);
        //}
        //else{
        //    pcout << "Input directory '" << input_dir << "' does not exists" << std::endl;
        //    return false;
        //}
        append_slash(output_dir);
        //if (!boost::filesystem::exists(output_dir.c_str())){
        //    pcout << "Output directory '" << output_dir << "' does not exists" << std::endl;
        //    return false;
        //}

        AQprop.Dirs.input = input_dir;
        AQprop.Dirs.output = output_dir;
    }
    prm.leave_subsection ();

    //+++++++++++++++++++++++++++++++++++++++++
    // GEOMETRY
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("B. Geometry  ========================================");
    {
        AQprop.geomtype = prm.get("a Geometry Type");

        if (AQprop.geomtype == "BOX"){
            prm.enter_subsection("A. Case BOX =---=---=---=---=---=---=---=---=---=");
            {
                std::vector<std::string> temp = Utilities::split_string_list(prm.get("a XYZ dimensions"));
                AQprop.Length = Utilities::string_to_double(temp);

                temp.clear();
                temp = Utilities::split_string_list(prm.get("b Left lower point"));
                AQprop.left_lower_point = Utilities::string_to_double(temp);
            }
            prm.leave_subsection();
        } else if (AQprop.geomtype == "FILE") {
            prm.enter_subsection("B. Case FILE =---=---=---=---=---=---=---=---=---");
            {
                AQprop.input_mesh_file = prm.get("a Input mesh file");
                AQprop.input_mesh_file = npsat_flow::resolve_relative_path(input_dir, AQprop.input_mesh_file);

                AQprop.rel_elev_file = prm.get("b Relative elevation file");
                if (!AQprop.rel_elev_file.empty()){
                    AQprop.rel_elev_file = npsat_flow::resolve_relative_path(input_dir, AQprop.rel_elev_file);
                    AQprop.use_rel_elev_file = true;
                }
                else{
                    AQprop.use_rel_elev_file = false;
                }

            }
            prm.leave_subsection();
        } else {
            std::cerr << AQprop.geomtype << " is Not Valid input" << std::endl;
        }

        prm.enter_subsection("C. Common parameters =---=---=---=---=---=---=---");
        {
            files.top = prm.get("a Top elevation function");
            files.bottom = prm.get("b Bottom elevation function");

            AQprop.xy_thres = prm.get_double("c x-y threshold");
            AQprop.z_thres = prm.get_double("d z threshold");
            AQprop.top_cloud_param.Power = prm.get_double("e Power for top");
            AQprop.top_cloud_param.Radius = prm.get_double("f Radius for top");
            AQprop.top_cloud_param.Radius = AQprop.top_cloud_param.Radius*AQprop.top_cloud_param.Radius;
            AQprop.top_cloud_param.Threshold = prm.get_double("c x-y threshold");
            AQprop.bot_cloud_param.Power = prm.get_double("g Power for bottom");
            AQprop.bot_cloud_param.Radius = prm.get_double("h Radius for bottom");
            AQprop.bot_cloud_param.Radius = AQprop.bot_cloud_param.Radius*AQprop.bot_cloud_param.Radius;
            AQprop.bot_cloud_param.Threshold = prm.get_double("c x-y threshold");
        }
        prm.leave_subsection ();
    }
    prm.leave_subsection ();


    //+++++++++++++++++++++++++++++++++++++++++
    // DISCRETIZATION
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("C. Discretization ===================================");
    {
        std::vector<std::string> temp = Utilities::split_string_list(prm.get("a Nxyz"));
        AQprop.Nxyz = Utilities::string_to_int(temp);

        std::string temp_str = prm.get("b Vertical discretization");

        AQprop.N_init_refinement = prm.get_integer("c Initial Refinement");

        AQprop.N_well_refinement = prm.get_integer("d Well Refinement");

        AQprop.N_streams_refinement = prm.get_integer("e Stream Refinement");

        AQprop.N_top_refinements = prm.get_integer("f Top Refinement");

        if (!AQprop.shared_flow_input)
            AQprop.N_Bnd_refinements = prm.get_integer("g Remaining Boundaries Refinement");


        if (temp_str != ""){
            std::vector<std::string> temp1 = Utilities::split_string_list(temp_str);
            AQprop.vert_discr = Utilities::string_to_double(temp1);
        }
        else{
            AQprop.vert_discr = linspace(0,1, AQprop.Nxyz[dim-1]);
        }
    }
    prm.leave_subsection ();


    //+++++++++++++++++++++++++++++++++++++++++
    // BOUNDARY CONDITIONS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("D. Boundary Conditions ==============================");
    {
        AQprop.dirichlet_file_names = prm.get("a Dirichlet file name");
        AQprop.ghb_file_name = "";
    }
    prm.leave_subsection ();


    //+++++++++++++++++++++++++++++++++++++++++
    // AQUIFER PARAMETERS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("E Aquifer Properties ================================");
    {
        files.kx = prm.get("a Hydraulic Conductivity KX");
        files.ky = prm.get("b Hydraulic Conductivity KY");
        files.kz = prm.get("c Hydraulic Conductivity KZ");
        files.porosity = prm.get("d Porosity");
    }
    prm.leave_subsection ();


    //+++++++++++++++++++++++++++++++++++++++++
    // SOURCES & SINKS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("F. Sources & Sinks ==================================");
    {
        files.recharge = prm.get("a Groundwater recharge");
        files.streams = prm.get("b Stream recharge");
        files.wells = prm.get("c Wells");
        // The legacy PRM declaration lives in Sources & Sinks. Both paths
        // now select the shared Neumann data file with the same grammar.
        AQprop.neumann_file_name = prm.get("d Neumann Conditions");

        AQprop.solver_param.rch_multiplier = prm.get_double("e Recharge multiplier");
        AQprop.wells.well_multiplier = prm.get_double("f Well multiplier");
        AQprop.streams.stream_multiplier = prm.get_double("g Stream multiplier");
    }
    prm.leave_subsection();


    //+++++++++++++++++++++++++++++++++++++++++
    // SOLVER PARAMETERS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("G. Solver parameters ================================");
    {
        AQprop.solver_param.NonLinearIter = prm.get_integer("a Nonlinear iterations");
        AQprop.solver_param.solver_tol = prm.get_double("b Solver tolerance");
        AQprop.solver_param.Maxiter = prm.get_integer("c Max iterations");
        AQprop.solver_param.output_details = prm.get_integer("d Output details");
    }
    prm.leave_subsection ();


    // Legacy PRM files may still contain this section. Reject adaptive solve
    // refinement explicitly; the INI schema no longer exposes these controls.
    if (!AQprop.shared_flow_input) {
        prm.enter_subsection("H. Refinement Parameters ============================");
        AssertThrow(prm.get_integer("a Max refinements iterations") == 0,
                    ExcMessage("Solution-based refinement has been removed."));
        prm.leave_subsection();
    }

    //+++++++++++++++++++++++++++++++++++++++++
    // PARTICLE TRACKING
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("I. Particle tracking ================================");
    {
        AQprop.part_param.bDoParticleTracking = prm.get_integer("a Enable particle tracking");

        prm.enter_subsection("A. Configuration =---=---=---=---=---=---=---=---=");
        {
            AQprop.part_param.method = prm.get_integer("a Tracking method");
            AQprop.part_param.step_size = prm.get_double("b Step size");
            AQprop.part_param.Stuck_iter = prm.get_integer("c Stuck iterations");
            AQprop.part_param.streaml_iter = prm.get_integer("d Streamline iterations");
            AQprop.part_param.Outmost_iter = prm.get_integer("e Outer iterations");
            AQprop.part_param.search_iter = prm.get_integer("f Search iterations");
            AQprop.part_param.Nparallel_particles = prm.get_integer("g N Particles in parallel");
        }
        prm.leave_subsection ();

        prm.enter_subsection("B. Initial particle locations =---=---=---=---=---=");
        {
            AQprop.part_param.Particles_in_file = prm.get("a Particles from file");

            AQprop.part_param.trace_wells = prm.get_integer("b Trace wells");
            AQprop.part_param.Wells_N_Layers = prm.get_integer("c Layers per well");
            AQprop.part_param.Wells_N_per_layer = prm.get_integer("d Particles per layer(well)");
            AQprop.part_param.radius = prm.get_double("e Distance from well");
            AQprop.part_param.PartDistribType = string2Enum_wellParticleDistributionType(prm.get("f Well Distribution type"));
        }
        prm.leave_subsection ();

        prm.enter_subsection("C. Particle Output configuration =---=---=---=---=---=");
        {
            std::string part_prefix = prm.get("a Particles Prefix");
            if (!AQprop.print_mesh_exit && AQprop.part_param.bDoParticleTracking == 1 && part_prefix.empty()){
                pcout << "I. Particle tracking->C. Particle Output configuration->a Particles Prefix: Is empty" << std::endl;
                return false;
            }
            else{
                AQprop.part_param.particle_prefix = AQprop.Dirs.output + part_prefix;
            }


            AQprop.part_param.simplify_thres = prm.get_double("b Simplify threshold");
            AQprop.part_param.Entity_freq = prm.get_integer("c Print entity frequency");
            AQprop.part_param.Streaml_freq = prm.get_integer("d Print streamline frequency");
        }
        prm.leave_subsection ();
    }
    prm.leave_subsection ();


    //+++++++++++++++++++++++++++++++++++++++++
    // OUTPUT PARAMETERS
    //+++++++++++++++++++++++++++++++++++++++++
    prm.enter_subsection("J. Output Parameters ================================");
    {
        AQprop.sim_prefix = prm.get("a Prefix");
        if (AQprop.sim_prefix.empty()){
            pcout << "J. Output Parameters->a Prefix: Is empty" << std::endl;
            return false;
        }


        prm.enter_subsection("A. Load/Save options =---=---=---=---=---=---=");
        {
            AQprop.solution_suffix = prm.get("a Savix");
            AQprop.solver_param.save_solution = prm.get_integer("b Save Solution");
            AQprop.solver_param.load_solution = prm.get_integer("c Load Solution");
            // The save option overwrites the load option
            if (AQprop.solver_param.save_solution > 0)
                AQprop.solver_param.load_solution = 0;
            if (AQprop.solver_param.save_solution > 0 || AQprop.solver_param.load_solution > 0){
                if(AQprop.solution_suffix.empty())
                    AQprop.solution_suffix = "sol";
            }
            AQprop.print_solution_vtk = prm.get_integer("d Print solution vtk");
            AQprop.print_velocity_cloud = prm.get_integer("e Print velocity field cloud");
            AQprop.print_element_graph = prm.get_integer("f Print dependency graph for cloud");
            AQprop.multiplier_velocity_print = prm.get_double("g Velocity multiplier");
            AQprop.part_param.velocity_multiplier = AQprop.multiplier_velocity_print;
            AQprop.print_bnd_cond = prm.get_integer("h Print Boundary conditions");
            AQprop.print_Average_Velocity = prm.get_integer("i Print Average Velocity");
            AQprop.print_GW_rch = prm.get_integer("j Print GW Recharge");
        }
        prm.leave_subsection ();

        prm.enter_subsection("B. Debug options =---=---=---=---=---=---=");
        {
            AQprop.print_init_mesh = prm.get_integer("a Print initial mesh");
            AQprop.print_point_top_cloud = prm.get_integer("b Print free surface point cloud");
            AQprop.dbg_scale_x = prm.get_double("c Domain Scale X");
            AQprop.dbg_scale_z = prm.get_double("d Domain Scale Z");
        }
        prm.leave_subsection ();

    }
    prm.leave_subsection ();

    return true;
}

template<int dim>
bool CL_arguments<dim>::read_model_files(AquiferProperties<dim>& aq, const ModelFiles &files) {
    // Both entry points load the same interpolation masters. Optional
    // tensor components default to Kx, and all masters resolve against Input.
    if (do_gather){
        // Now that we know the input path read the gather entities if npsat runs in gather mode
        bool tf = is_input_a_scalar(entity_arg);
        if (tf){
            int NEntities = dealii::Utilities::string_to_int(entity_arg);
            EntityIDs.clear();
            EntityIDs.resize(NEntities);
            for (int ii = 0; ii < NEntities; ++ii)
                EntityIDs[ii] = ii;
        }
        else{
            if(!get_entity_ids_from_file(input_dir+entity_arg)){
                return false;
            }

        }
    }


    const auto master = [&](const std::string &filename) {
        auto result = std::make_shared<npsat_flow::InterpInterface<dim>>();
        result->read_master_file(filename, 1.0, mpi_communicator, aq.Dirs.input);
        return result;
    };
    aq.top_elevation = master(files.top);
    aq.bottom_elevation = master(files.bottom);
    aq.Porosity = master(files.porosity);
    aq.GroundwaterRecharge = master(files.recharge);
    aq.HydraulicConductivity.resize(dim);
    aq.HKuse.assign(dim, false);
    aq.HydraulicConductivity[0] = master(files.kx);
    aq.HKuse[0] = true;
    if (!files.kz.empty()) {
        aq.HydraulicConductivity[dim-1] = master(files.kz);
        aq.HKuse[dim-1] = true;
    }
    if (dim == 3 && !files.ky.empty()) {
        aq.HydraulicConductivity[1] = master(files.ky);
        aq.HKuse[1] = true;
    }
    const auto &k = aq.HydraulicConductivity;
    if (dim == 3 && aq.HKuse[1])
        aq.HK_function = new ConductivityFunction<dim>(k[0], k[1], k[2] ? k[2] : k[0]);
    else if (aq.HKuse[dim-1])
        aq.HK_function = new ConductivityFunction<dim>(k[0], k[dim-1]);
    else
        aq.HK_function = new ConductivityFunction<dim>(k[0]);

    // The INI source loader uses the shared geometry/rate pair instead.
    if (!files.streams.empty())
        aq.have_streams = aq.streams.read_streams(npsat_flow::resolve_relative_path(aq.Dirs.input, files.streams));
    if (!files.wells.empty())
        aq.have_wells = aq.wells.read_wells(npsat_flow::resolve_relative_path(aq.Dirs.input, files.wells));
    return true;
}

template<int dim>
bool CL_arguments<dim>::read_ini_file(AquiferProperties<dim>& aq) {
    npsat_input::FlowOptions options;
    options.read(param_file, mpi_communicator);
    if (!validate_only) {
        struct stat output_info;
        npsat_input::require(stat(options.output_path.c_str(), &output_info) == 0 &&
                            (output_info.st_mode & S_IFDIR),
                            "Output directory does not exist: " + options.output_path);
    }
    aq.main_param_file = param_file;
    aq.shared_flow_input = true;
    aq.confined = options.value<int>("Simulation.Confined") == 1;
    aq.top_refinement_depth = options.value<int>("Refinement.TopDepth");
    aq.dirichlet_refinements = options.value<int>("Refinement.Dirichlet");
    aq.ghb_refinements = options.value<int>("Refinement.GHB");
    aq.neumann_refinements = options.value<int>("Refinement.Neumann");
    aq.well_min_screen_length = options.value<double>("Refinement.WellMinScreenLength");
    aq.well_min_screen_cell_fraction = options.value<double>("Refinement.WellMinScreenCellFraction");
    aq.print_mesh_with_prop = options.value<int>("Output.Print_mesh_with_prop") == 1;
    aq.print_mesh_exit = options.value<int>("Output.Print_mesh_exit") == 1;
    aq.ichnos.enabled = options.value<int>("Output.Save_ichnos_data") == 1;
    aq.ichnos.format = npsat_input::FlowOptions::lower(options.value<std::string>("Output.Ichnos_format"));
    aq.ichnos.points_per_cell = options.value<int>("Output.Ichnos_points_per_cell");
    aq.ichnos.write_graph = options.value<int>("Output.Ichnos_write_graph") == 1;
    aq.ichnos.batch_size = options.value<int>("Output.Velocity_write_batch_size");
    aq.ichnos.max_attempts = options.value<int>("Output.Ichnos_write_max_attempts");
    aq.ichnos.retry_delay_seconds = options.value<int>("Output.Ichnos_write_retry_delay_seconds");
    aq.stress_step = options.value<int>("Simulation.Start_step");
    aq.boundary_half_width = options.value<double>("BC.HalfWidth");
    aq.boundary_min_overlap = options.value<double>("BC.MinOverlap");
    ModelFiles files;
    if (!read_options(aq, options, files)) return false;
    aq.ghb_file_name = options.value<std::string>("BC.GHB");
    aq.neumann_file_name = options.value<std::string>("BC.Neumann");
    if (!read_model_files(aq, files)) return false;
    read_ini_data(aq, options);
    return true;
}

template<int dim>
void CL_arguments<dim>::read_ini_data(AquiferProperties<dim>& aq, npsat_input::FlowOptions &options) {
    // Read shared source records and pin all properties to the selected
    // scenario before any grid or solver object is constructed.
    options.read_source_files(mpi_communicator);
    npsat_input::require(validate_only || aq.print_mesh_exit || options.sources.wells.empty() ||
                        options.value<std::string>("FEM.WellModel") == "legacy",
                        "MNW assembly is milestone 3. Use FEM.WellModel=legacy explicitly for comparison.");
    aq.top_elevation->select_steady_step(aq.stress_step);
    aq.bottom_elevation->select_steady_step(aq.stress_step);
    aq.Porosity->select_steady_step(aq.stress_step);
    aq.GroundwaterRecharge->select_steady_step(aq.stress_step);
    for (const auto &k : aq.HydraulicConductivity) if (k) k->select_steady_step(aq.stress_step);

    // Validate boundary tables before mesh setup (also for --validate-only).
    npsat_flow::DirichletBoundary<dim> boundary;
    boundary.set_lateral_matching_tolerances(aq.boundary_half_width, aq.boundary_min_overlap);
    boundary.read_data(aq.dirichlet_file_names, 1.0, mpi_communicator, 17, aq.Dirs.input);
    for (const auto &part : boundary.get_parts()) part.interp->select_steady_step(aq.stress_step);
    npsat_flow::GHBBoundary<dim> ghb;
    ghb.set_lateral_matching_tolerances(aq.boundary_half_width, aq.boundary_min_overlap);
    ghb.read_data(aq.ghb_file_name, 1.0, 1.0, mpi_communicator, 1000, aq.Dirs.input);
    for (const auto &part : ghb.get_parts()) {
        part.head_interp->select_steady_step(aq.stress_step);
        part.conductance_interp->select_steady_step(aq.stress_step);
    }
    npsat_flow::NeumannBoundary<dim> neumann;
    neumann.set_lateral_matching_tolerances(aq.boundary_half_width, aq.boundary_min_overlap);
    neumann.read_data(aq.neumann_file_name, 1.0, mpi_communicator, 2000, aq.Dirs.input);
    neumann.select_steady_step(aq.stress_step);
    // Transient metadata is accepted but not used in this steady solver. Validate
    // supplied interpolation files to prevent unnoticed stale/malformed inputs.
    for (const char *key : {"Properties.Sy", "Properties.Ss", "IC.Head"}) {
        if (!options.value<std::string>(key).empty()) {
            npsat_flow::InterpInterface<dim> unused;
            unused.read_master_file(options.value<std::string>(key), 1.0, mpi_communicator, aq.Dirs.input);
            unused.select_steady_step(aq.stress_step);
            if (std::string(key) == "Properties.Sy")
                aq.specific_yield = std::make_shared<npsat_flow::InterpInterface<dim>>(std::move(unused));
            else if (std::string(key) == "Properties.Ss")
                aq.specific_storage = std::make_shared<npsat_flow::InterpInterface<dim>>(std::move(unused));
        }
    }
    if (!options.value<std::string>("Simulation.Delta_time_file").empty()) {
        npsat_flow::TimeSeriesData<double> time;
        time.read_data(options.path("Simulation.Delta_time_file"), mpi_communicator);
    }
    if (aq.geomtype == "FILE") {
        std::string mesh;
        npsat_flow::read_text_file_mpi(aq.input_mesh_file, mpi_communicator, mesh);
        npsat_input::require(!mesh.empty(), "Empty mesh file");
        if (aq.use_rel_elev_file) npsat_flow::read_text_file_mpi(aq.rel_elev_file, mpi_communicator, mesh);
    }

    for (const auto &record : options.sources.wells) {
        PointId point;
        point.x = record.x; point.y = record.y; point.id = record.id;
        aq.wells.WellsAsCloud.pts.push_back(point);
        Well<dim> well;
        well.top[0] = record.x; well.bottom[0] = record.x;
        if (dim == 3) { well.top[1] = record.y; well.bottom[1] = record.y; }
        well.top[dim-1] = record.top; well.bottom[dim-1] = record.bottom;
        well.Qtot = record.rate; well.well_id = record.id;
        aq.wells.wells.insert(std::make_pair(record.id, well));
    }
    aq.wells.Nwells = options.sources.wells.size();
    aq.have_wells = aq.wells.Nwells > 0;
    if (aq.have_wells) {
        aq.wells.wellIndex.reset(new pointid_kd_tree(2, aq.wells.WellsAsCloud,
                                     nanoflann::KDTreeSingleIndexAdaptorParams(10)));
        aq.wells.wellIndex->buildIndex();
    }
    if (!options.sources.streams.empty()) {
        std::istringstream data(options.sources.legacy_stream_text());
        aq.have_streams = aq.streams.read_streams(data, "validated shared stream data");
        npsat_input::require(aq.have_streams, "Cannot initialize stream geometry");
    }
    if (print_config || validate_only)
        print_selected_config(aq, options, boundary);
}

template<int dim>
void CL_arguments<dim>::print_selected_config(const AquiferProperties<dim>& aq,
    const npsat_input::FlowOptions &options, const npsat_flow::DirichletBoundary<dim>& boundary) {
    if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0) options.print(std::cout);
    Point<dim> sample;
    if (aq.geomtype == "BOX")
        for (unsigned d = 0; d < dim; ++d) sample[d] = aq.left_lower_point[d] + 0.5*aq.Length[d];
    pcout << std::setprecision(17) << "Selected.Center.Top=" << aq.top_elevation->interpolate(sample, 0)
          << "\nSelected.Center.Bottom=" << aq.bottom_elevation->interpolate(sample, 0)
          << "\nSelected.Center.Kxy=" << aq.HydraulicConductivity[0]->interpolate(sample, 0)
          << "\nSelected.Center.Recharge=" << aq.GroundwaterRecharge->interpolate(sample, 0) << '\n';
    for (unsigned i = 0; i < boundary.get_parts().size(); ++i)
        pcout << "Selected.Center.Dirichlet." << i << '='
              << boundary.get_parts()[i].interp->interpolate(sample, 0) << '\n';
    pcout << "INPUT_VALIDATION_OK\n";
}

template <int dim>
int CL_arguments<dim>::get_np(){
    return nproc_solve;
}

template <int dim>
int CL_arguments<dim>::get_nSc(){
    return nStreamlineChunks;
}

//template <int dim>
//void CL_arguments<dim>::Debug_Prop(){
//    pcout << AQprop.geomtype << std::endl;
//}

template <int dim>
bool CL_arguments<dim>::get_entity_ids_from_file(std::string filename){
    std::ifstream  datafile(filename.c_str());
    if (!datafile.good()){
        std::cout << "Can't open the file" << filename << std::endl;
        return false;
    }
    else
    {
        char buffer[512];
        int Nentities;
        int id;
        datafile.getline(buffer,512);
        std::istringstream inp1(buffer);
        inp1 >> Nentities;
        EntityIDs.resize(Nentities);
        for (int i = 0; i < Nentities; ++i){
            datafile.getline(buffer,512);
            std::istringstream inp(buffer);
            inp >> id;
            EntityIDs[i] = id;
        }
    }
    return true;
}

#endif // USER_INPUT_H
