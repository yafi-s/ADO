#include "rules.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>
#include <vector>

namespace {

constexpr double pi = 3.1415926535897932384626433832795;
constexpr double radians = pi / 180.0;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr int32_t max_count = std::numeric_limits<int32_t>::max();
struct Invalid {};

template <typename Function>
int32_t boundary(Function work) noexcept {
    try {
        work();
        return 0;
    } catch (const Invalid &) {
        return 1;
    } catch (const std::bad_alloc &) {
        return 2;
    } catch (...) {
        return 3;
    }
}

void require(bool ok) {
    if (!ok) throw Invalid{};
}

void buffer(int32_t count, const void *data) {
    require(count >= 0 && (count == 0 || data != nullptr));
}

void offsets(int32_t count, const int32_t *starts, int32_t end) {
    require(count >= 0 && end >= 0 && starts && starts[0] == 0 && starts[count] == end);
    for (int32_t i = 0; i < count; ++i) require(starts[i] <= starts[i + 1]);
}

const double *row(const double *data, int32_t i, int stride) {
    return data + static_cast<std::size_t>(i) * stride;
}

void finite_rows(int32_t count, const double *data, int stride) {
    buffer(count, data);
    for (std::size_t i = 0; i < static_cast<std::size_t>(count) * stride; ++i)
        require(std::isfinite(data[i]));
}

void car_rows(int32_t count, const double *cars) {
    finite_rows(count, cars, 6);
    for (int32_t i = 0; i < count; ++i) {
        const double *c = row(cars, i, 6);
        require(c[3] >= 0.0 && c[4] >= 0.0 && c[5] >= 0.0);
    }
}

void pairs(int32_t owners, int32_t count, const int32_t *starts,
           const int32_t *indices, int32_t limit) {
    offsets(owners, starts, count);
    buffer(count, indices);
    for (int32_t i = 0; i < count; ++i) require(indices[i] >= 0 && indices[i] < limit);
}

void paths(int32_t owners, int32_t npaths, int32_t npoints,
           const int32_t *owner_starts, const int32_t *point_starts,
           const double *points, int stride) {
    offsets(owners, owner_starts, npaths);
    offsets(npaths, point_starts, npoints);
    finite_rows(npoints, points, stride);
}

struct Point { double x, y; };
struct Segment {
    Point a;
    double dx, dy, length, denominator, start;
};
using Line = std::vector<Segment>;

Line make_line(const double *points, int32_t begin, int32_t end, int stride) {
    require(end - begin >= 2);
    Line line;
    line.reserve(end - begin - 1);
    double start = 0.0;
    for (int32_t i = begin; i < end - 1; ++i) {
        const double *a = row(points, i, stride);
        const double *b = a + stride;
        double dx = b[0] - a[0], dy = b[1] - a[1];
        double length = std::hypot(dx, dy);
        line.push_back({{a[0], a[1]}, dx, dy, length, std::max(length * length, 1e-9), start});
        start += length;
    }
    return line;
}

using Lines = std::vector<Line>;
Lines make_lines(int32_t count, const int32_t *starts, const double *points, int stride) {
    Lines lines;
    lines.reserve(count);
    for (int32_t p = 0; p < count; ++p)
        lines.push_back(make_line(points, starts[p], starts[p + 1], stride));
    return lines;
}

struct Projection { double along, off; };

// The reference's scalar projection subtracts absolute coordinates; its bulk
// projection subtracts relative coordinates. Keep their rounding at thresholds.
template <bool scalar>
Projection project(const Line &line, Point q) {
    Projection best{0.0, inf};
    for (const Segment &s : line) {
        double rx = q.x - s.a.x, ry = q.y - s.a.y;
        double t = std::clamp((rx * s.dx + ry * s.dy) / s.denominator, 0.0, 1.0);
        double ex, ey;
        if constexpr (scalar) {
            ex = (s.a.x + t * s.dx) - q.x;
            ey = (s.a.y + t * s.dy) - q.y;
        } else {
            ex = rx - t * s.dx;
            ey = ry - t * s.dy;
        }
        double off = std::hypot(ex, ey);
        if (off < best.off) best = {s.start + t * s.length, off}; // first nearest segment wins
    }
    return best;
}

struct Heading {
    double co, si;
    explicit Heading(double yaw) : co(std::cos(yaw * radians)), si(std::sin(yaw * radians)) {}
    Point world(const double *car, double forward, double side) const {
        return {car[0] + forward * co - side * si, car[1] + forward * si + side * co};
    }
};

double modulo(double x, double period) {
    double r = std::fmod(x, period);
    return r < 0.0 ? r + period : r;
}

void yield_params(const double *params) {
    finite_rows(1, params, 6);
    require(params[0] > 0.0);
}

void check_crossing_room(double room) {
    require(room >= 0.0 || room == -inf);
}

struct WalkerTarget { double cap; bool marked = false; };

WalkerTarget walker_target(const Line &line, const double *person, double speed,
                           double half_len, double half_wide, double reach, double crossing_room,
                           bool crossing_stop, const double *params) {
    const auto [px, py] = Point{person[0], person[1]};
    double vx = person[2], vy = person[3];
    bool in_road = person[4] != 0.0;
    auto [s, off] = project<true>(line, {px, py});
    if (s <= 0.0 || s > reach) return {inf};
    double denom = std::max(speed, 1.5);
    double t_front = std::min(std::max(s - half_len, 0.0) / denom, 3.0);
    double t_rear = std::min(std::max(s + half_len, 0.0) / denom, 3.0);
    double t_mid = 0.5 * (t_front + t_rear);
    double off2 = std::min({
        project<true>(line, {px + vx * t_front, py + vy * t_front}).off,
        project<true>(line, {px + vx * t_mid, py + vy * t_mid}).off,
        project<true>(line, {px + vx * t_rear, py + vy * t_rear}).off,
    });
    double clearance = half_wide + 0.9;
    bool walking = std::hypot(vx, vy) > 0.3;
    if (s <= half_len * 0.5 && !(walking && off2 < off && off2 < clearance)) return {inf};
    bool in_way = (in_road && off < clearance + 0.6)
        || (walking && off2 < clearance && (in_road || off < 4.5))
        || off < half_wide + params[3];
    if (in_way && !walking && off > half_wide + params[3] && person[5] > params[4])
        in_way = false;
    if (in_way) {
        double room = std::max(s - half_len - params[1], 0.0);
        if (crossing_room == -inf) return {0.0, true};
        bool marked = crossing_room != inf && (crossing_stop || speed * speed / (2.0 * params[0]) <= crossing_room);
        if (marked) room = std::min(room, crossing_room);
        double target = std::sqrt(2.0 * params[0] * room);
        return {target < 1.0 ? 0.0 : target, marked};
    }
    if (off < half_wide + params[3] + 0.7)
        return {std::sqrt(params[5] * params[5] + 2.0 * params[0] * std::max(s - half_len, 0.0))};
    return {inf};
}

} // namespace

int32_t CR_CALL cr_abi_version(void) { return 3; }

int32_t CR_CALL cr_along_many(int32_t npathpoints, const double *pathxy, int32_t nquery,
                              const double *queryxy, double *out_along, double *out_off) {
    return boundary([&] {
        finite_rows(npathpoints, pathxy, 2);
        finite_rows(nquery, queryxy, 2);
        buffer(nquery, out_along);
        buffer(nquery, out_off);
        Line line = make_line(pathxy, 0, npathpoints, 2);
        for (int32_t i = 0; i < nquery; ++i) {
            const double *q = row(queryxy, i, 2);
            auto result = project<false>(line, {q[0], q[1]});
            out_along[i] = result.along;
            out_off[i] = result.off;
        }
    });
}

int32_t CR_CALL cr_walker_target(int32_t npathpoints, const double *pathxy, const double *person,
                                 double speed, double half_len, double half_wide, double reach,
                                 double crossing_room, int32_t crossing_stop, const double *params, double *out_cap) {
    return boundary([&] {
        finite_rows(npathpoints, pathxy, 2);
        finite_rows(1, person, 6);
        yield_params(params);
        check_crossing_room(crossing_room);
        require(crossing_stop == 0 || crossing_stop == 1);
        buffer(1, out_cap);
        require(std::isfinite(speed) && std::isfinite(half_len) && std::isfinite(half_wide)
                && std::isfinite(reach) && speed >= 0.0 && half_len >= 0.0 && half_wide >= 0.0);
        *out_cap = walker_target(make_line(pathxy, 0, npathpoints, 2), person, speed,
                                 half_len, half_wide, reach, crossing_room, crossing_stop != 0, params).cap;
    });
}

int32_t CR_CALL cr_yield(int32_t ncars, const double *cars, int32_t npeople, const double *people,
                         int32_t npaths, int32_t npoints, const int32_t *car_path_offsets,
                         const int32_t *path_point_offsets, const double *xy, int32_t nrooms,
                         const double *crossing_rooms, int32_t *crossing_stops, const double *params,
                         double *caps, int32_t *walker_indices, int32_t *hit_counts) {
    return boundary([&] {
        car_rows(ncars, cars);
        finite_rows(npeople, people, 6);
        paths(ncars, npaths, npoints, car_path_offsets, path_point_offsets, xy, 2);
        require(nrooms == 0 || static_cast<int64_t>(npaths) * npeople == nrooms);
        buffer(nrooms, crossing_rooms);
        buffer(nrooms, crossing_stops);
        for (int32_t k = 0; k < nrooms; ++k) {
            check_crossing_room(crossing_rooms[k]);
            require(crossing_stops[k] == 0 || crossing_stops[k] == 1);
        }
        yield_params(params);
        buffer(ncars, caps);
        buffer(ncars, walker_indices);
        buffer(ncars, hit_counts);
        Lines lines = make_lines(npaths, path_point_offsets, xy, 2);
        for (int32_t i = 0; i < ncars; ++i) {
            caps[i] = inf;
            walker_indices[i] = -1;
            hit_counts[i] = 0;
            if (car_path_offsets[i] == car_path_offsets[i + 1]) continue;
            const double *c = row(cars, i, 6);
            double speed = c[3], half_len = c[4], wide = std::max(c[5], params[2]);
            double reach = half_len + speed * 1.5 + speed * speed / (2.0 * params[0]) + 8.0;
            for (int32_t j = 0; j < npeople; ++j) {
                const double *person = row(people, j, 6);
                bool close = std::hypot(person[0] - c[0], person[1] - c[1]) < reach + 2.0;
                if (!close && !nrooms) continue;
                for (int32_t p = car_path_offsets[i]; p < car_path_offsets[i + 1]; ++p) {
                    std::size_t k = static_cast<std::size_t>(p) * npeople + j;
                    if (!close) {
                        crossing_stops[k] = 0;
                        continue;
                    }
                    double room = nrooms ? crossing_rooms[k] : inf;
                    auto target = walker_target(lines[p], person, speed, half_len, wide, reach,
                                                room, nrooms && crossing_stops[k], params);
                    if (nrooms) crossing_stops[k] = target.marked;
                    if (target.cap >= speed + 0.5) continue;
                    require(hit_counts[i] < max_count);
                    ++hit_counts[i];
                    if (target.cap < caps[i]) {
                        caps[i] = target.cap;
                        walker_indices[i] = j;
                    }
                }
            }
        }
    });
}

namespace {
int32_t sample_intervals(double half, double step) {
    double intervals = std::max(1.0, std::ceil(2.0 * half / step));
    require(intervals < max_count);
    return static_cast<int32_t>(intervals);
}

double sample(double half, int32_t index, int32_t intervals) {
    // linspace sets its last value to the endpoint explicitly.
    return index == intervals ? half : -half + index * (2.0 * half / intervals);
}

std::vector<Point> outline(const double *car, double step) {
    int32_t along = sample_intervals(car[4], step), across = sample_intervals(car[5], step);
    std::vector<Point> body;
    body.reserve(2 * (static_cast<std::size_t>(along) + across));
    Heading heading(car[2]);
    for (double side : {-car[5], car[5]})
        for (int32_t i = 0; i <= along; ++i)
            body.push_back(heading.world(car, sample(car[4], i, along), side));
    for (double forward : {-car[4], car[4]})
        for (int32_t i = 1; i < across; ++i)
            body.push_back(heading.world(car, forward, sample(car[5], i, across)));
    return body;
}

// Gaps need only a distance predicate. Stop at the first segment within the
// threshold; the result equals testing the minimum over all segments.
bool within(const Line &line, const std::vector<Point> &probes, double limit) {
    for (const Point &q : probes) {
        for (const Segment &s : line) {
            double rx = q.x - s.a.x, ry = q.y - s.a.y;
            double t = std::clamp((rx * s.dx + ry * s.dy) / s.denominator, 0.0, 1.0);
            double ex = rx - t * s.dx, ey = ry - t * s.dy;
            if (std::abs(ex) <= limit && std::abs(ey) <= limit && std::hypot(ex, ey) <= limit)
                return true;
        }
    }
    return false;
}
} // namespace

int32_t CR_CALL cr_gaps(int32_t ncars, const double *cars, const int32_t *mode,
                        int32_t npairs, const int32_t *car_pair_offsets, const int32_t *other_indices,
                        int32_t npaths, int32_t npoints, const int32_t *car_path_offsets,
                        const int32_t *path_point_offsets, const double *xym, const double *params,
                        int32_t *out_flags, int32_t *coming_indices, int32_t *hold_indices) {
    return boundary([&] {
        car_rows(ncars, cars);
        buffer(ncars, mode);
        pairs(ncars, npairs, car_pair_offsets, other_indices, ncars);
        paths(ncars, npaths, npoints, car_path_offsets, path_point_offsets, xym, 3);
        finite_rows(1, params, 3);
        require(params[2] > 0.0);
        buffer(ncars, out_flags);
        buffer(ncars, coming_indices);
        buffer(ncars, hold_indices);
        Lines lines(npaths); // Only incoming movers need projected segments.
        for (int32_t i = 0; i < ncars; ++i) {
            out_flags[i] = 0;
            coming_indices[i] = hold_indices[i] = -1;
            require(mode[i] >= 0 && mode[i] <= 2);
            if (mode[i] == 0 || car_pair_offsets[i] == car_pair_offsets[i + 1]) continue;
            const double *c = row(cars, i, 6);
            auto body = outline(c, params[2]);
            std::vector<Point> ahead;
            for (int32_t p = car_path_offsets[i]; p < car_path_offsets[i + 1]; ++p) {
                for (int32_t j = path_point_offsets[p]; j < path_point_offsets[p + 1]; ++j) {
                    const double *q = row(xym, j, 3);
                    if (q[2] >= c[4] && q[2] <= c[4] + params[0]) ahead.push_back({q[0], q[1]});
                }
            }
            for (int32_t k = car_pair_offsets[i]; k < car_pair_offsets[i + 1]; ++k) {
                int32_t other = other_indices[k];
                double wide = row(cars, other, 6)[5];
                bool occupied = true;
                for (int32_t p = car_path_offsets[other]; p < car_path_offsets[other + 1]; ++p) {
                    if (lines[p].empty())
                        lines[p] = make_line(xym, path_point_offsets[p], path_point_offsets[p + 1], 3);
                    occupied = occupied && within(lines[p], body, wide);
                    if (coming_indices[i] < 0 && within(lines[p], ahead, c[5] + wide + params[1]))
                        coming_indices[i] = other;
                }
                if (occupied) {
                    out_flags[i] = 1;
                    break;
                }
            }
            if (mode[i] == 2 && !out_flags[i]) hold_indices[i] = coming_indices[i];
        }
    });
}

int32_t CR_CALL cr_guard(int32_t ncars, int32_t nthings, const double *things, int32_t hero_index,
                         int32_t npairs, const int32_t *car_pair_offsets, const int32_t *other_indices,
                         int32_t npaths, int32_t npoints, const int32_t *car_path_offsets,
                         const int32_t *path_point_offsets, const double *xy, const double *params,
                         double *caps, int32_t *blocker_indices, int32_t *hero_crossing_flags) {
    return boundary([&] {
        car_rows(nthings, things);
        require(ncars >= 0 && ncars <= nthings && hero_index >= -1 && hero_index < nthings);
        pairs(ncars, npairs, car_pair_offsets, other_indices, nthings);
        paths(ncars, npaths, npoints, car_path_offsets, path_point_offsets, xy, 2);
        finite_rows(1, params, 3);
        require(params[0] > 0.0);
        buffer(ncars, caps);
        buffer(ncars, blocker_indices);
        buffer(ncars, hero_crossing_flags);
        Lines lines = make_lines(npaths, path_point_offsets, xy, 2);
        std::vector<std::array<Point, 6>> corners(nthings);
        for (int32_t j = 0; j < nthings; ++j) {
            const double *o = row(things, j, 6);
            Heading heading(o[2]);
            std::size_t index = 0;
            for (double fx : {-1.0, 0.0, 1.0})
                for (double fy : {-1.0, 1.0})
                    corners[j][index++] = heading.world(o, fx * o[4], fy * o[5]);
        }
        std::vector<double> first(nthings, inf);
        std::vector<int32_t> ordered;
        for (int32_t i = 0; i < ncars; ++i) {
            caps[i] = inf;
            blocker_indices[i] = -1;
            hero_crossing_flags[i] = 0;
            const double *c = row(things, i, 6);
            ordered.clear();
            for (int32_t p = car_path_offsets[i]; p < car_path_offsets[i + 1]; ++p) {
                for (int32_t k = car_pair_offsets[i]; k < car_pair_offsets[i + 1]; ++k) {
                    int32_t owner = other_indices[k];
                    for (const Point &q : corners[owner]) {
                        auto [along, off] = project<false>(lines[p], q);
                        if (along > c[4] * 0.5 && off < c[5] + params[2]) {
                            if (first[owner] == inf) ordered.push_back(owner);
                            first[owner] = std::min(first[owner], along);
                        }
                    }
                }
            }
            // Python iterates its dictionary in first-hit order across lane
            // then arc. This decides the reason when two target speeds tie.
            for (int32_t owner : ordered) {
                const double *o = row(things, owner, 6);
                double turn = std::abs(modulo(o[2] - c[2] + 180.0, 360.0) - 180.0);
                double ahead_speed = o[3] > 0.5 ? std::max(o[3] * std::cos(turn * radians), 0.0) : 0.0;
                double room = std::max(first[owner] - c[4] - params[1], 0.0);
                first[owner] = inf;
                double target = std::sqrt(ahead_speed * ahead_speed + 2.0 * params[0] * room);
                if (target < 1.0 && ahead_speed < 0.5) target = 0.0;
                if (target < c[3] + 0.5 && target < caps[i]) {
                    caps[i] = target;
                    blocker_indices[i] = owner;
                    hero_crossing_flags[i] = owner == hero_index && o[3] > 0.5 && turn > 60.0;
                }
            }
        }
    });
}

namespace {
double bend_cap(const double *xy, int32_t begin, int32_t end, const double *params) {
    // Point zero is the vehicle's own position, which may be off the lane.
    if (end - begin < 6) return inf;
    std::vector<double> heading, lengths;
    heading.reserve(end - begin - 2);
    lengths.reserve(end - begin - 2);
    double previous = 0.0, correction = 0.0, station = 0.0;
    for (int32_t j = begin + 1; j < end - 1; ++j) {
        const double *a = row(xy, j, 2);
        double dx = a[2] - a[0], dy = a[3] - a[1];
        double angle = std::atan2(dy, dx);
        double delta = angle - previous;
        if (j > begin + 1 && std::abs(delta) >= pi) {
            double wrapped = modulo(delta + pi, 2.0 * pi) - pi;
            if (wrapped == -pi && delta > 0.0) wrapped = pi; // NumPy's half-period tie
            correction += wrapped - delta;
        }
        previous = angle;
        heading.push_back(angle + correction);
        lengths.push_back(station);
        station += std::max(std::hypot(dx, dy), 1e-3);
    }
    double cap = inf;
    for (std::size_t i = 0; i + 3 < heading.size(); ++i) {
        double bend = std::abs(heading[i + 3] - heading[i]) /
                      std::max(lengths[i + 3] - lengths[i], 1e-3);
        if (bend < 0.01) continue;
        double fast = std::sqrt(params[0] / bend);
        double allowed = std::sqrt(fast * fast + 2.0 * params[1] * std::max(lengths[i] - 2.0, 0.0));
        cap = std::min(cap, allowed);
    }
    return cap;
}

struct WaitingDriver {
    double x, y;
    Heading heading;

    bool has_turn(double px, double py) const {
        double dx = px - x, dy = py - y;
        double ahead = dx * heading.co + dy * heading.si;
        double side = -dx * heading.si + dy * heading.co;
        return ahead > 0.0 && ahead < 18.0 && std::abs(side) < 8.0;
    }
};
} // namespace

int32_t CR_CALL cr_bends(int32_t ncars, const double *cars, int32_t npaths, int32_t npoints,
                         const int32_t *car_path_offsets, const int32_t *path_point_offsets,
                         const double *xy, const double *params, double *caps) {
    return boundary([&] {
        car_rows(ncars, cars);
        paths(ncars, npaths, npoints, car_path_offsets, path_point_offsets, xy, 2);
        finite_rows(1, params, 2);
        require(params[0] > 0.0 && params[1] > 0.0);
        buffer(ncars, caps);
        for (int32_t i = 0; i < ncars; ++i) {
            caps[i] = inf;
            int32_t p = car_path_offsets[i], count = car_path_offsets[i + 1] - p;
            require(count <= 1);
            double speed = row(cars, i, 6)[3];
            if (count == 0 || speed < 3.0) continue;
            double cap = bend_cap(xy, path_point_offsets[p], path_point_offsets[p + 1], params);
            if (cap < speed + 0.5) caps[i] = cap;
        }
    });
}

int32_t CR_CALL cr_kerb(int32_t ncars, const double *cars, int32_t npriority, const double *priority_xyyaw,
                        int32_t nprobes, const double *probes4, const double *params,
                        int32_t *danger_flags, int32_t *crossing_turn_flags, int32_t *current_turn_flags) {
    return boundary([&] {
        car_rows(ncars, cars);
        finite_rows(npriority, priority_xyyaw, 3);
        finite_rows(nprobes, probes4, 4);
        finite_rows(1, params, 2);
        buffer(nprobes, danger_flags);
        buffer(nprobes, crossing_turn_flags);
        buffer(nprobes, current_turn_flags);
        std::vector<WaitingDriver> drivers;
        drivers.reserve(npriority);
        for (int32_t j = 0; j < npriority; ++j) {
            const double *d = row(priority_xyyaw, j, 3);
            drivers.push_back({d[0], d[1], Heading(d[2])});
        }
        for (int32_t i = 0; i < nprobes; ++i) {
            const double *q = row(probes4, i, 4);
            danger_flags[i] = crossing_turn_flags[i] = current_turn_flags[i] = 0;
            for (int32_t j = 0; j < ncars; ++j) {
                const double *c = row(cars, j, 6);
                if (c[3] > params[0] && std::hypot(c[0] - q[0], c[1] - q[1]) <= params[1]) {
                    danger_flags[i] = 1;
                    break;
                }
            }
            for (const WaitingDriver &d : drivers) {
                if (d.has_turn(q[2], q[3])) crossing_turn_flags[i] = 1;
                if (d.has_turn(q[0], q[1])) current_turn_flags[i] = 1;
                if (crossing_turn_flags[i] && current_turn_flags[i]) break;
            }
        }
    });
}

int32_t CR_CALL cr_kerb_refuges(int32_t nwalkers, int32_t ncandidates,
                                const int32_t *walker_candidate_offsets, const double *candidate_xy,
                                int32_t npaths, int32_t npoints, const int32_t *walker_path_offsets,
                                const int32_t *path_point_offsets, const double *path_xy,
                                const double *clearances, int32_t *chosen_indices) {
    return boundary([&] {
        offsets(nwalkers, walker_candidate_offsets, ncandidates);
        finite_rows(ncandidates, candidate_xy, 2);
        paths(nwalkers, npaths, npoints, walker_path_offsets, path_point_offsets, path_xy, 2);
        finite_rows(npaths, clearances, 1);
        for (int32_t p = 0; p < npaths; ++p) require(clearances[p] >= 0.0);
        buffer(nwalkers, chosen_indices);
        Lines lines = make_lines(npaths, path_point_offsets, path_xy, 2);
        for (int32_t w = 0; w < nwalkers; ++w) {
            chosen_indices[w] = -1;
            int32_t first = walker_candidate_offsets[w];
            for (int32_t i = first; i < walker_candidate_offsets[w + 1]; ++i) {
                const double *q = row(candidate_xy, i, 2);
                int32_t p = walker_path_offsets[w], end = walker_path_offsets[w + 1];
                while (p < end && project<false>(lines[p], {q[0], q[1]}).off >= clearances[p]) ++p;
                if (p == end) {
                    chosen_indices[w] = i - first;
                    break;
                }
            }
        }
    });
}

namespace {
struct LaneSample { double back, off; };

LaneSample nearest_sample(const double *lane, int32_t begin, int32_t end, const double *car) {
    LaneSample best{0.0, inf};
    for (int32_t j = begin; j < end; ++j) {
        const double *p = row(lane, j, 3);
        double off = std::hypot(p[0] - car[0], p[1] - car[1]);
        if (off < best.off) best = {p[2], off};
    }
    return best;
}

bool beside_station(const double *lane, int32_t begin, int32_t end, double back) {
    for (int32_t j = begin; j < end; ++j)
        if (std::abs(row(lane, j, 3)[2] - back) <= 2.0) return true;
    return false;
}

bool can_merge(const double *cars, int32_t ncars, int32_t me, double back, double merge_room,
               const std::vector<LaneSample> &open) {
    const double *c = row(cars, me, 6);
    Heading heading(c[2]);
    for (int32_t j = 0; j < ncars; ++j) {
        if (j == me) continue;
        const double *o = row(cars, j, 6);
        double dx = o[0] - c[0], dy = o[1] - c[1], lengths = c[4] + o[4];
        double ahead = dx * heading.co + dy * heading.si, side = -dx * heading.si + dy * heading.co;
        if (ahead > 0.0 && ahead < lengths + merge_room && std::abs(side) < 2.5) return false;
        if (open[j].off >= 2.6) continue;
        double separation = back - open[j].back;
        if (separation > 0.0 && separation < lengths + 3.0 + 0.5 * c[3]) return false;
        if (separation <= 0.0 && -separation < lengths + 4.0 + 1.5 * o[3]) return false;
    }
    return true;
}
} // namespace

int32_t CR_CALL cr_closures(int32_t ncars, const double *cars, int32_t nclosures, const double *meta,
                            int32_t nclosed, const int32_t *closed_offsets, const double *closed_xyb,
                            int32_t nopen, const int32_t *open_offsets, const double *open_xyb,
                            const double *params, int32_t *actions, double *caps) {
    return boundary([&] {
        require(ncars >= 0 && nclosures >= 0);
        const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
        require(ncars == 0 || static_cast<std::size_t>(nclosures) <= limit / static_cast<std::size_t>(ncars));
        require(ncars == 0 || nclosures == 0 || (actions && caps));
        car_rows(ncars, cars);
        finite_rows(nclosures, meta, 3);
        offsets(nclosures, closed_offsets, nclosed);
        finite_rows(nclosed, closed_xyb, 3);
        offsets(nclosures, open_offsets, nopen);
        finite_rows(nopen, open_xyb, 3);
        finite_rows(1, params, 4);
        if (nclosures == 0 || ncars == 0) return;
        std::vector<LaneSample> open(ncars);
        for (int32_t h = 0; h < nclosures; ++h) {
            const double *closure = row(meta, h, 3);
            int32_t begin = open_offsets[h], end = open_offsets[h + 1];
            for (int32_t j = 0; j < ncars; ++j)
                open[j] = nearest_sample(open_xyb, begin, end, row(cars, j, 6));
            for (int32_t i = 0; i < ncars; ++i) {
                std::size_t k = static_cast<std::size_t>(h) * ncars + i;
                actions[k] = CR_CLOSURE_NONE;
                caps[k] = inf;
                const double *c = row(cars, i, 6);
                if (std::abs(modulo(c[2] - closure[0] + 180.0, 360.0) - 180.0) > 60.0) continue;
                auto closed = nearest_sample(closed_xyb, closed_offsets[h], closed_offsets[h + 1], c);
                if (closed.off >= 1.4) {
                    if (open[i].off < 1.4 && open[i].back < params[0] + 10.0)
                        actions[k] = CR_CLOSURE_OPEN;
                    continue;
                }
                double gap = closed.back - closure[1] - c[4];
                if (gap < -2.0 || gap > params[0]) continue;
                bool beside = closure[2] != 0.0 && beside_station(open_xyb, begin, end, closed.back);
                if (beside && gap > params[1] && can_merge(cars, ncars, i, closed.back, params[3], open)) {
                    actions[k] = CR_CLOSURE_MERGE;
                    continue;
                }
                actions[k] = beside ? CR_CLOSURE_DISABLE_WAIT : CR_CLOSURE_WAIT;
                double target = std::sqrt(2.0 * 2.5 * std::max(gap - params[2], 0.0));
                if (target < 1.0) target = 0.0;
                if (target < c[3] + 0.5) caps[k] = target;
            }
        }
    });
}
