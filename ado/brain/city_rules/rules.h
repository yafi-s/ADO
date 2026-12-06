#ifndef ADO_CITY_RULES_H
#define ADO_CITY_RULES_H

#include <stdint.h>

#ifdef _WIN32
#define CR_API __declspec(dllexport)
#define CR_CALL __cdecl
#else
#define CR_API
#define CR_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Counts and offsets are in rows, with a final one-past-the-end offset.
 * Vehicle rows: x,y,yaw(degrees),speed,half_length,half_width.
 * Person rows: x,y,vx,vy,in_road,standing_seconds.
 * All buffers belong to the caller. Missing caps are +infinity and missing
 * indices are -1. Status: 0 success, 1 invalid input, 2 no memory, 3 failure. */
CR_API int32_t CR_CALL cr_abi_version(void);

CR_API int32_t CR_CALL cr_along_many(
    int32_t npathpoints, const double *pathxy, int32_t nquery, const double *queryxy,
    double *out_along, double *out_off);

/* mode: 0 skip, 1 check for already out, 2 may hold. Each path row is x,y,station.
 * params: ahead distance, side padding, outline step. */
CR_API int32_t CR_CALL cr_gaps(
    int32_t ncars, const double *cars, const int32_t *mode,
    int32_t npairs, const int32_t *car_pair_offsets, const int32_t *other_indices,
    int32_t npaths, int32_t npoints, const int32_t *car_path_offsets,
    const int32_t *path_point_offsets, const double *xym, const double *params,
    int32_t *out_flags, int32_t *coming_indices, int32_t *hold_indices);

/* Things start with the ncars vehicle rows. A missing hero is -1.
 * params: deceleration, stopping gap, side padding. */
CR_API int32_t CR_CALL cr_guard(
    int32_t ncars, int32_t nthings, const double *things, int32_t hero_index,
    int32_t npairs, const int32_t *car_pair_offsets, const int32_t *other_indices,
    int32_t npaths, int32_t npoints, const int32_t *car_path_offsets,
    const int32_t *path_point_offsets, const double *xy, const double *params,
    double *caps, int32_t *blocker_indices, int32_t *hero_crossing_flags);

/* Yield params: deceleration, stopping gap, minimum half width, side room,
 * wave-on time, passing speed. Hits count every accepted (walker,path) pair.
 * crossing_rooms[p*npeople + j] is the remaining distance for the bumper to
 * stop before the marking on path p for person j. +Infinity means unmarked,
 * -infinity means the footprint already overlaps, and nrooms=0 omits the matrix.
 * crossing_stops has the same shape: input 1 retains a previous marked stop,
 * output 1 means a full yield selected this marking, even above the hit threshold. */
CR_API int32_t CR_CALL cr_yield(
    int32_t ncars, const double *cars, int32_t npeople, const double *people,
    int32_t npaths, int32_t npoints, const int32_t *car_path_offsets,
    const int32_t *path_point_offsets, const double *xy, int32_t nrooms,
    const double *crossing_rooms, int32_t *crossing_stops, const double *params,
    double *caps, int32_t *walker_indices, int32_t *hit_counts);

CR_API int32_t CR_CALL cr_walker_target(
    int32_t npathpoints, const double *pathxy, const double *person,
    double speed, double half_len, double half_wide, double reach, double crossing_room, int32_t crossing_stop,
    const double *params, double *out_cap);

/* Each active car has one full lane path, beginning at the car's position.
 * params: lateral acceleration, braking deceleration. */
CR_API int32_t CR_CALL cr_bends(
    int32_t ncars, const double *cars, int32_t npaths, int32_t npoints,
    const int32_t *car_path_offsets, const int32_t *path_point_offsets,
    const double *xy, const double *params, double *caps);

/* Priority rows: x,y,yaw(degrees). Probe rows: current x,y, crossing x,y.
 * params: kerb danger speed threshold (m/s), kerb reach (m). */
CR_API int32_t CR_CALL cr_kerb(
    int32_t ncars, const double *cars, int32_t npriority, const double *priority_xyyaw,
    int32_t nprobes, const double *probes4, const double *params,
    int32_t *danger_flags, int32_t *crossing_turn_flags, int32_t *current_turn_flags);

/* Each walker has ordered candidate endpoints and zero or more blocker paths.
 * Each path has at least two xy rows and a finite nonnegative clearance.
 * Return the first walker-local candidate index at least the required distance
 * from every path, or -1 if none qualify. */
CR_API int32_t CR_CALL cr_kerb_refuges(
    int32_t nwalkers, int32_t ncandidates, const int32_t *walker_candidate_offsets,
    const double *candidate_xy, int32_t npaths, int32_t npoints,
    const int32_t *walker_path_offsets, const int32_t *path_point_offsets,
    const double *path_xy, const double *clearances, int32_t *chosen_indices);

enum cr_closure_action {
    CR_CLOSURE_NONE = 0, CR_CLOSURE_OPEN = 1, CR_CLOSURE_WAIT = 2,
    CR_CLOSURE_DISABLE_WAIT = 3, CR_CLOSURE_MERGE = 4
};

/* Meta rows: yaw(degrees), tip station, has adjacent lane. Lane rows: x,y,back.
 * Params: reach, minimum merge distance, waiting distance, room ahead to merge.
 * Outputs: nclosures by ncars, closure first. Cooldowns and command eligibility
 * are applied by the caller; only waiting actions can carry a finite speed cap. */
CR_API int32_t CR_CALL cr_closures(
    int32_t ncars, const double *cars, int32_t nclosures, const double *meta,
    int32_t nclosed, const int32_t *closed_offsets, const double *closed_xyb,
    int32_t nopen, const int32_t *open_offsets, const double *open_xyb,
    const double *params, int32_t *actions, double *caps);

#ifdef __cplusplus
}
#endif
#endif
