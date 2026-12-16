#ifndef NPSAT_NEUMANN_BOUNDARY_H
#define NPSAT_NEUMANN_BOUNDARY_H

#include <deal.II/distributed/tria.h>

#include "BC/boundary_base.h"
#include "interpolation/interpolation_function.h"

namespace npsat_flow {
using namespace dealii;

/**
 * Prescribed inward flux boundaries using the common v2 boundary grammar:
 *
 * N
 * TYPE nv flux_master
 * x1 y1
 * ...
 * xnv ynv
 *
 * TYPE is BOT, EDGE, or EDGETOP. TOP is deliberately rejected: top prescribed
 * flux is groundwater recharge and belongs in Sources.Rch_Data.
 */
template <int dim>
class NeumannBoundary
{
public:
    struct Part {
        BoundaryKind kind;
        BoundaryRegion<dim> region;
        types::boundary_id boundary_id = numbers::invalid_boundary_id;
        std::shared_ptr<InterpInterface<dim>> interp;
        std::unique_ptr<InterpolationFunction<dim>> function;

        void set(BoundaryKind kind_in,
                 BoundaryRegion<dim> region_in,
                 types::boundary_id boundary_id_in,
                 std::shared_ptr<InterpInterface<dim>> interp_in)
        {
            kind = kind_in;
            region = std::move(region_in);
            boundary_id = boundary_id_in;
            interp = std::move(interp_in);
            function.reset(new InterpolationFunction<dim>(interp));
        }
    };

    using TriaType = parallel::distributed::Triangulation<dim>;
    using CellIterator = typename TriaType::active_cell_iterator;

    void clear() { parts.clear(); }

    void set_lateral_matching_tolerances(double half_width,
                                         double min_overlap_length)
    {
        AssertThrow(std::isfinite(half_width) && half_width > 0.0,
                    ExcMessage("BC.HalfWidth must be positive."));
        AssertThrow(std::isfinite(min_overlap_length) && min_overlap_length >= 0.0,
                    ExcMessage("BC.MinOverlap must be nonnegative."));
        lateral_half_width = half_width;
        min_lateral_overlap = min_overlap_length;
    }

    void read_data(const std::string &filename,
                   double factor = 1.0,
                   MPI_Comm comm = MPI_COMM_WORLD,
                   types::boundary_id first_custom_id = 2000,
                   const std::string &input_path = "")
    {
        clear();
        if (filename.empty())
            return;

        const std::string boundary_file = resolve_relative_path(input_path, filename);
        std::string boundary_text;
        read_text_file_mpi(boundary_file, comm, boundary_text);
        std::istringstream in(boundary_text);

        int n_parts = 0;
        in >> n_parts;
        AssertThrow(in && n_parts >= 0 &&
                    static_cast<std::size_t>(n_parts) <= boundary_text.size(),
                    ExcMessage("Invalid Neumann file: " + boundary_file));
        parts.resize(static_cast<unsigned int>(n_parts));

        for (int i = 0; i < n_parts; ++i) {
            std::string type_string;
            std::string flux_master;
            int n_vertices = 0;
            in >> type_string >> n_vertices >> flux_master;
            AssertThrow(in && n_vertices > 0 &&
                        static_cast<std::size_t>(n_vertices) <= boundary_text.size(),
                        ExcMessage("Invalid Neumann boundary record"));

            const BoundaryKind kind = boundary_kind_from_string(type_string);
            AssertThrow(kind != BoundaryKind::TOP,
                        ExcMessage("TOP Neumann is not supported; use Sources.Rch_Data."));
            AssertThrow((kind == BoundaryKind::BOT && n_vertices >= 2) ||
                        ((kind == BoundaryKind::EDGE || kind == BoundaryKind::EDGETOP) &&
                         n_vertices >= 2),
                        ExcMessage("Neumann BOT needs a rectangle/polygon and lateral types need a polyline."));

            std::vector<Point<dim>> points(static_cast<unsigned int>(n_vertices));
            for (int iv = 0; iv < n_vertices; ++iv) {
                double x = 0.0, y = 0.0;
                in >> x >> y;
                AssertThrow(in && std::isfinite(x) && std::isfinite(y),
                            ExcMessage("Invalid Neumann vertex"));
                points[static_cast<unsigned int>(iv)][0] = x;
                points[static_cast<unsigned int>(iv)][1] = y;
            }

            BoundaryRegion<dim> region;
            region.points = points;
            if (kind == BoundaryKind::BOT) {
                if (points.size() == 2)
                    region.set_rectangle(points);
                else
                    region.set_polygon(points);
            } else {
                region.set_lateral_polyline_buffer(points, lateral_half_width);
            }

            std::shared_ptr<InterpInterface<dim>> interp(new InterpInterface<dim>());
            interp->read_master_file(flux_master, factor, comm, input_path,
                                     lateral_half_width, min_lateral_overlap);
            parts[static_cast<unsigned int>(i)].set(
                kind, std::move(region),
                static_cast<types::boundary_id>(first_custom_id + i),
                std::move(interp));
        }

        std::string trailing;
        AssertThrow(!(in >> trailing), ExcMessage("Unexpected trailing token in Neumann file: " + trailing));
    }

    void select_steady_step(unsigned int step)
    {
        for (auto &part : parts)
            part.interp->select_steady_step(step);
    }

    unsigned int size() const { return parts.size(); }
    const std::vector<Part> &get_parts() const { return parts; }

    std::vector<unsigned int> matching_parts(const CellIterator &cell,
                                             unsigned int iface) const
    {
        std::vector<unsigned int> matches;
        for (unsigned int i = 0; i < parts.size(); ++i)
            if (face_matches(cell, iface, parts[i]))
                matches.push_back(i);
        return matches;
    }

    const Part *part_for_boundary_id(types::boundary_id id) const
    {
        for (const auto &part : parts)
            if (part.boundary_id == id)
                return &part;
        return nullptr;
    }

    void assign_to_triangulation(TriaType &triangulation)
    {
        for (auto cell = triangulation.begin_active(); cell != triangulation.end(); ++cell) {
            if (!(cell->is_locally_owned() || cell->is_ghost()))
                continue;
            for (unsigned int iface = 0; iface < GeometryInfo<dim>::faces_per_cell; ++iface) {
                if (!cell->face(iface)->at_boundary())
                    continue;
                const std::vector<unsigned int> matches = matching_parts(cell, iface);
                if (matches.empty())
                    continue;
                AssertThrow(matches.size() == 1, ExcMessage("Overlapping Neumann boundary parts."));
                AssertThrow(cell->face(iface)->user_index() == 0,
                            ExcMessage("Neumann overlaps another boundary condition."));
                cell->face(iface)->set_all_boundary_ids(parts[matches[0]].boundary_id);
                cell->face(iface)->set_user_index(3);
            }
        }
    }

private:
    std::vector<Part> parts;
    double lateral_half_width = 20.0;
    double min_lateral_overlap = 5.0;

    static std::vector<Point<dim>> face_points(const CellIterator &cell,
                                                unsigned int iface)
    {
        std::vector<Point<dim>> result;
        for (unsigned int iv = 0; iv < GeometryInfo<dim>::vertices_per_face; ++iv)
            result.push_back(cell->face(iface)->vertex(iv));
        return result;
    }

    static std::pair<Point<dim>, Point<dim>>
    projected_lateral_edge(const std::vector<Point<dim>> &points)
    {
        const double tolerance = 1.0e-10;
        std::vector<Point<dim>> unique;
        for (const auto &point : points) {
            bool found = false;
            for (const auto &other : unique) {
                const double dx = point[0] - other[0];
                const double dy = point[1] - other[1];
                if (std::sqrt(dx*dx + dy*dy) <= tolerance) {
                    found = true;
                    break;
                }
            }
            if (!found)
                unique.push_back(point);
        }
        AssertThrow(unique.size() == 2,
                    ExcMessage("Expected two unique XY vertices on a lateral face."));
        return std::make_pair(unique[0], unique[1]);
    }

    bool face_matches(const CellIterator &cell, unsigned int iface,
                      const Part &part) const
    {
        if (!cell->face(iface)->at_boundary())
            return false;
        const unsigned int top = GeometryInfo<dim>::faces_per_cell - 1;
        const unsigned int bottom = GeometryInfo<dim>::faces_per_cell - 2;

        if (part.kind == BoundaryKind::BOT)
            return iface == bottom && part.region.face_polygon_intersects(face_points(cell, iface));

        if (iface == top || iface == bottom)
            return false;
        if (part.kind == BoundaryKind::EDGETOP && !cell->face(top)->at_boundary())
            return false;

        const auto edge = projected_lateral_edge(face_points(cell, iface));
        if (part.region.lateral_buffer_intersection_length(edge.first, edge.second) <
            min_lateral_overlap)
            return false;
        return !part.interp->requires_lateral_face_overlap() ||
               part.interp->face_matches_lateral_overlap(edge.first, edge.second);
    }
};

} // namespace npsat_flow

#endif
