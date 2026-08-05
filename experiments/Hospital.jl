module Hospital

#=
	Urgency-aware hospital corridor navigation, following:
	"Urgency-Aware Navigation for Emergency-Service Robotics via Ordered-Preference Games"
	(Sections 3-10). This is a first feasibility pass at the paper's 3-agent toy example
	(Sec. 10); the 4-agent extension (Sec. 11) reuses the same machinery.

	Deliberate simplifications vs. the paper (flagged so they can be revisited):
	- [2026-07-30] Three-layer safety/interference design, after two simpler
	  two-layer attempts each failed differently (see git history around
	  2026-07-30 for both):
	  (a) urgency-agnostic hard floor + soft preference for all-but-top tiers —
	      the floor, being duplicated into every player including the highest-
	      urgency one, visibly broke that agent's otherwise-total independence.
	  (b) asymmetric hard top-tier + soft for the rest, *no* urgency-agnostic
	      floor at all — restored the top agent's independence, but left
	      same-urgency mutual pairs (and any intermediate tiers) with *no* hard
	      backstop whatsoever; empirically this let a real near-total collision
	      through (min separation ≈0.017 vs. a required 0.6) between two
	      same-urgency agents under infeasibility.
	  The current design keeps both hard mechanisms *simultaneously*, at two
	  different distances:
	  - `shared_pairwise_collision_avoidance` (paper eq. 6): hard,
	    urgency-agnostic, every pair (including the highest-urgency agent, whose
	    independence is no longer total — this is the accepted cost) keeps
	    `safety_clearance` apart. `safety_clearance` is already the full
	    pairwise gap (diameter-style, like `urgency_clearance`), not a per-agent
	    radius to be summed — the only place a *radius* (half of it) exists at
	    all is in plotting, purely for drawing each agent's circle. This alone
	    guarantees no actual collision, full stop, regardless of what the
	    urgency-tiered layers below decide.
	  - `safety_hard_violation`: an *additional* hard constraint, asymmetric,
	    covering only each player's single *highest*-urgency neighbor
	    (`hard_neighbors_by_player`), at the larger `urgency_clearance` distance
	    (independent of `safety_clearance`). [2026-08-01] Now soft by default
	    (`urgency_top_as_preference = true`, opt back to hard with `false`) —
	    the top-tier neighbor group is folded into `preference_level_groups_
	    by_player` instead (as its highest-priority entry) and reuses
	    `safety_margin_preference`, rather than calling this function at all
	    (`hard_neighbors_by_player` comes back empty in that case, which this
	    function already treats as a no-op). Switched to default after an
	    empirical MPC run showed no regression — collisions still bounded only
	    by the `safety_clearance` floor as always, agent independence
	    unaffected. When hard (`urgency_top_as_preference = false`), this is
	    what keeps a real priority gap between "must stay `safety_clearance`
	    from anyone" and "must stay a *bigger* `urgency_clearance` from the
	    single most urgent neighbor" — both hard, top tier demands more room.
	  - `safety_margin_preference` (paper eq. 11-13): a *soft*, ordered
	    preference-constraint stack, also at `urgency_clearance`, for every
	    *strictly-higher*-urgency tier except the top one (any intermediate
	    urgency levels) when `urgency_top_as_preference = false`, or *including*
	    the top tier (as the highest-priority entry) when `true` (the default)
	    — see `preference_level_groups_by_player`. Placed above `goal_and_
	    corridor_objective`. This is purely additional give-way on top of the
	    hard `safety_clearance` floor, which already guarantees no collision
	    for these pairs regardless.
	  Still deviates from the paper in that the highest-urgency agent isn't
	  fully independent (the floor above touches it too — the paper doesn't
	  address this since it never gives the top agent zero constraints in the
	  first place). [2026-08-01] Same-urgency mutual peers no longer enter the
	  ordered preference tuple at all (`safety_neighbors_by_player` now uses
	  strictly-`>`, not `>=`), matching the paper's design (Sec. 10: "since they
	  have the same urgency level, they do not prioritize one another") — they
	  remain covered only by the hard `safety_clearance` floor, like every pair.
	- [2026-07-30] `goal_objective` (J_tar) and `corridor_objective` (J_cor) are
	  scalarized into a single preference level (`goal_and_corridor_objective`,
	  simple unweighted sum) rather than two separate ordered levels. A strict
	  order between them (either direction — the paper's target ≻ corridor, or
	  this codebase's earlier corridor ≻ target) lets whichever ranks higher
	  categorically suppress the other; concretely, with corridor ranked above
	  target, an agent mid-detour around another agent would rather reverse back
	  toward the nominal corridor than keep making goal progress off-corridor.
	  A single weighted sum trades the two off simultaneously instead.
	- Control set ‖u‖ ≤ v_max (paper eq. 4) is enforced as a hard equality-embedded
	  squared-violation term (same mechanism used for collision avoidance, not the
	  disabled `inequality_constraints` GOOP path) — exact at convergence, but only
	  approximately respected at unconverged intermediate iterates.
	- Nominal corridor region C_i is not specified numerically in the paper for this
	  scenario; here it defaults to the straight (infinite) line through the agent's
	  start and goal, and J_cor is the summed squared distance to that line (not
	  clamped to the start↔goal segment — see `corridor_objective`).
	- The safety radii r_i are not given numeric values in the paper's toy
	  example; reasonable defaults are chosen in `demo` and will likely need
	  tuning (this codebase's other experiments are known to be
	  parameter-sensitive). [2026-07-31] Implemented here as a single flat
	  `safety_clearance` (the full pairwise gap directly, matching
	  `urgency_clearance`'s convention) rather than per-agent r_i summed
	  pairwise — a per-agent radius only exists for plotting (half of
	  `safety_clearance`, for drawing each agent's circle).
	- [2026-07-31] `safety_as_preference` (default `false`, opt-in): re-expresses
	  `safety_clearance` as each player's innermost GOOP preference-constraint
	  (`safety_clearance_preference`) instead of the always-hard equality
	  embedding (`shared_pairwise_collision_avoidance`), mirroring robotic_arm_
	  core.jl's pattern where safety is the innermost preference rather than a
	  constraint bolted on outside the `preferences` array. Reportedly needed
	  for `dual_warmstart = :all_except_innermost_stationarity` to produce
	  accurate results, since a player whose innermost level is a plain
	  objective has no genuine innermost-stationarity dual for that mode to
	  rely on. Trades the exact no-collision guarantee for that structural
	  completeness when enabled — kept opt-in specifically because this
	  codebase measured real near-total collisions (min separation ≈0.017-0.048
	  vs. required ≈0.6) the last time safety was purely a soft preference (git
	  history around 2026-07-30).
=#

using CairoMakie: CairoMakie
using LaTeXStrings: @L_str
using BlockArrays
using JLD2, Dates, Random
using LinearAlgebra: norm
using ReducedGOOP
using TimerOutputs: @timeit, reset_timer!

const TO = ReducedGOOP.TO

include(joinpath(@__DIR__, "dynamics.jl"))
include(joinpath(@__DIR__, "plotting.jl"))

# ── Problem definition ─────────────────────────────────────────────────────────

function get_setup(
	num_players;
	urgency_levels,
	Δt = 0.3,
	planning_horizon = 10,
	v_max = 3.0,
	safety_clearance = 0.6,
	urgency_clearance = 0.5,
	safety_as_preference = false, # [2026-07-31] opt-in test mode: see `safety_clearance_preference`
	urgency_top_as_preference = true, # [2026-08-01] default as of empirical test; see `hard_neighbors_by_player` below
	control_minimization = true, # [2026-08-03] toggles the lowest-priority `control_objective` level on/off
)
	length(urgency_levels) == num_players ||
		error("urgency_levels must have one entry per player.")

	state_dimension = 2   # p = [px, py]
	control_dimension = 2 # u = [vx, vy], directly controlled velocity (single integrator)
	dynamics_dimension = state_dimension + control_dimension

	primal_dimensions = fill(dynamics_dimension * planning_horizon, num_players)
	parameter_dimensions = fill(state_dimension + state_dimension, num_players) # (initial_state, goal_position)

	dummy_primals = BlockArray(zeros(sum(primal_dimensions)), primal_dimensions)
	dummy_parameters = BlockArray(zeros(sum(parameter_dimensions)), parameter_dimensions)

	unflatten_parameters = function (θ)
		θ_iter = Iterators.Stateful(θ)
		initial_state = first(θ_iter, state_dimension)
		goal_position = first(θ_iter, state_dimension)
		(; initial_state, goal_position)
	end

	function flatten_parameters(; initial_state, goal_position)
		vcat(initial_state, goal_position)
	end

	function squared_violation(h)
		"h(x) ≥ 0	<=> (min(h(x), 0))^2 = 0"
		return (min(h, 0))^2
	end

	trajectory(z; player) =
		unflatten_trajectory(z[Block(player)], state_dimension, control_dimension)

	function goal_objective(; player)
		"J_tar (paper eq. 14): squared distance between the terminal position and the goal."
		function (z, θ)
			(; xs) = trajectory(z; player)
			(; goal_position) = unflatten_parameters(θ[Block(player)])
			sum((xs[end] .- goal_position) .^ 2)
		end
	end

	function control_objective(; player)
		"""
		[2026-08-04] Control-effort regularizer, restricted to the component of
		`u` *perpendicular* to the fixed start→goal direction — same cross-
		product projection `corridor_objective` uses on the position offset,
		applied here to the control vector instead. Penalizes only lateral
		("sideways") control effort; movement directly toward the goal is left
		completely unpenalized, so this can never fight goal-reaching the way an
		isotropic ‖u‖² regularizer would. Lowest-priority tie-breaker, not in the
		paper (previously isotropic; see git history around 2026-08-03).
		"""
		function (z, θ)
			(; us) = trajectory(z; player)
			(; initial_state, goal_position) = unflatten_parameters(θ[Block(player)])
			segment = goal_position .- initial_state
			segment_length_sq = sum(segment .^ 2) + 1e-9
			sum(us) do u
				cross = segment[1] * u[2] - segment[2] * u[1]
				cross^2 / segment_length_sq
			end
		end
	end

	function corridor_objective(; player)
		"""
		J_cor (paper eq. 15): summed squared distance to the start→goal corridor
		(default nominal corridor). Simplified to the distance to the *infinite* line
		through start/goal (a closed-form algebraic expression) rather than the
		clamped *segment* projection, since the clamp/projection was a contributor
		to an earlier symbolic-compile blowup in the urgency-margin term. Revisit
		once the baseline solves.
		"""
		function (z, θ)
			(; xs) = trajectory(z; player)
			(; initial_state, goal_position) = unflatten_parameters(θ[Block(player)])
			segment = goal_position .- initial_state
			segment_length_sq = sum(segment .^ 2) + 1e-9
			sum(xs) do x
				offset = x .- initial_state
				cross = segment[1] * offset[2] - segment[2] * offset[1]
				cross^2 / segment_length_sq
			end
		end
	end

	function goal_and_corridor_objective(; player)
		"""
		Scalarized combination of `goal_objective` (J_tar) and `corridor_objective`
		(J_cor) into a single preference level, rather than two separate ordered
		levels. Previously corridor ranked strictly *above* goal in the
		lexicographic order (see git history around 2026-07-30), which meant any
		detour off the nominal corridor — even one needed to make progress toward
		the goal around another agent — was suppressed ahead of goal progress
		itself; this was the suspected cause of an agent reversing direction
		mid-run instead of finishing an unavoidable detour. A single weighted sum
		lets the two trade off simultaneously instead of one categorically
		dominating the other.
		"""
		goal_term = goal_objective(; player)
		corridor_term = corridor_objective(; player)
		function (z, θ)
			goal_term(z, θ) + corridor_term(z, θ)
		end
	end

	function shared_pairwise_collision_avoidance(z, _)
		"""
		Hard safety constraint (paper eq. 6): every pair, regardless of urgency,
		must keep `safety_clearance` apart — already the full pairwise gap
		(diameter-style, like `urgency_clearance`), not a per-agent radius to be
		summed. Urgency-agnostic and symmetric (duplicated into every player's
		own equality set below) — this is the physical no-overlap floor that
		always holds, no matter what the urgency-tiered layers below decide to
		trade off. Restored after an asymmetric-only design left same-urgency
		mutual pairs with *no* hard backstop at all and let a real near-total
		collision through (git history around 2026-07-30) — this floor is what
		prevents that regardless of tier.
		"""
		trajectories = map(i -> trajectory(z; player = i), 1:num_players)
		xs = map(t -> t.xs, trajectories)
		horizon_len = length(xs[1])
		min_clearance_sq = safety_clearance^2
		mapreduce(vcat, ((i, j) for i in 1:num_players for j in (i+1):num_players)) do (i, j)
			map(1:horizon_len) do t
				sum((xs[i][t] - xs[j][t]) .^ 2) - min_clearance_sq
			end
		end
	end

	function safety_hard_violation(z, agent, neighbors)
		"""
		*Additional* hard equality-embedded pairwise-distance constraint against
		only the single *highest*-urgency tier a player is responsible for (see
		`hard_neighbors_by_player` below) — asymmetric, using the flat
		`urgency_clearance` distance (independent of, and larger than,
		`safety_clearance`), on top of the urgency-agnostic floor above. A
		strictly-lower-urgency neighbor must keep the full `urgency_clearance`
		away from its highest-urgency neighbor — hard, not negotiable — while
		the higher-urgency agent's own constraint set omits that neighbor
		entirely (it never yields; combined with the floor above, which *does*
		still apply to it, this is the only interference-related term that ever
		touches it). Using a strictly larger, hard "give-way" distance (rather
		than reusing `safety_clearance`) is what keeps a meaningful priority gap
		between "must stay `safety_clearance` away from anyone" and "must stay a
		*bigger* `urgency_clearance` away from the single most urgent neighbor".
		"""
		isempty(neighbors) && return Any[]
		trajectory_i = trajectory(z; player = agent)
		horizon_len = length(trajectory_i.xs)
		clearance_sq = urgency_clearance^2
		mapreduce(vcat, neighbors) do j
			trajectory_j = trajectory(z; player = j)
			map(1:horizon_len) do t
				dist_sq = sum((trajectory_i.xs[t] .- trajectory_j.xs[t]) .^ 2)
				squared_violation(dist_sq - clearance_sq)
			end
		end
	end

	function safety_margin_preference(; player, neighbors)
		"""
		Preference-constraint level (`is_prioritized_constraint = true`), paper
		eq. 11's urgency-interference margin: returns one `dist_sq - clearance_sq`
		entry per (neighbor, horizon-point) pair — positive/zero means
		"satisfied", negative means violated. Uses the same flat `urgency_
		clearance` distance as `safety_hard_violation` above (independent of, and
		larger than, `safety_clearance`) — this is *purely additional* give-way
		on top of the hard `safety_clearance` floor from `shared_pairwise_
		collision_avoidance`, which already guarantees no actual collision
		regardless.
		GOOP's own `smooth_piecewise_preference_objective` (src/goop.jl) turns
		this into a smooth per-level penalty automatically. `neighbors` are all
		agents at one specific urgency level (see `preference_level_groups_by_
		player` below, which excludes each player's single *highest*-urgency
		tier — that one is hard instead, via `safety_hard_violation`); multiple
		neighbors at that level are summed independently (not `min`-aggregated
		per paper eq. 12), consistent with this codebase's established
		convention. Being a preference, this can be traded off under
		infeasibility — a safe degradation, since the hard floor above still
		guarantees no actual collision for these (non-top) pairs too.
		"""
		function (z, θ)
			trajectory_i = trajectory(z; player)
			horizon_len = length(trajectory_i.xs)
			clearance_sq = urgency_clearance^2
			mapreduce(vcat, neighbors) do j
				trajectory_j = trajectory(z; player = j)
				map(1:horizon_len) do t
					dist_sq = sum((trajectory_i.xs[t] .- trajectory_j.xs[t]) .^ 2)
					dist_sq - clearance_sq
				end
			end
		end
	end

	function safety_clearance_preference(; player)
		"""
		[2026-07-31] Opt-in test mode (`safety_as_preference = true`): re-expresses
		the base `safety_clearance` floor as a genuine GOOP preference-constraint
		(`is_prioritized_constraint = true`), placed as every player's innermost
		(highest-priority) level, instead of the always-hard equality embedding
		in `shared_pairwise_collision_avoidance`. Mirrors robotic_arm_core.jl's
		`robot_inequality`/`child_ground_speed_inequality` pattern, where safety
		itself is the innermost preference level rather than a constraint bolted
		on outside the `preferences`/`is_prioritized_constraint` arrays — this is
		reportedly required for `dual_warmstart = :all_except_innermost_
		stationarity` to produce accurate results, since a player whose innermost
		level is a plain objective (`is_prioritized_constraint = false`) has no
		genuine innermost-stationarity dual for that machinery to rely on.
		Unlike `shared_pairwise_collision_avoidance`, this is *not* hard — under
		infeasibility it can be traded off like any other preference, so turning
		this mode on trades the exact no-collision guarantee for dual_warmstart
		structural completeness. Covers *every* other player (urgency-agnostic,
		matching the floor it replaces), not just same-or-higher-urgency
		neighbors like `safety_margin_preference`.
		"""
		function (z, θ)
			trajectory_i = trajectory(z; player)
			horizon_len = length(trajectory_i.xs)
			clearance_sq = safety_clearance^2
			mapreduce(vcat, [j for j in 1:num_players if j != player]) do j
				trajectory_j = trajectory(z; player = j)
				map(1:horizon_len) do t
					dist_sq = sum((trajectory_i.xs[t] .- trajectory_j.xs[t]) .^ 2)
					dist_sq - clearance_sq
				end
			end
		end
	end

	function control_bound_violation(z, i)
		"‖u‖ ≤ v_max (paper eq. 4), as a single magnitude constraint per step rather than an axis-aligned box."
		v_max_sq = v_max^2
		(; us) = trajectory(z; player = i)
		map(us) do u
			squared_violation(v_max_sq - sum(u .^ 2))
		end
	end

	# Neighbors each player *additionally* keeps `urgency_clearance` away from
	# (on top of the urgency-agnostic `safety_clearance` floor everyone already
	# gets): strictly-higher urgency only — same-urgency (mutual) peers are
	# excluded entirely as of [2026-08-01], since the base `safety_clearance`
	# floor already hard-guarantees no collision between them regardless, and
	# the paper's own design never has same-level peers prioritize one another
	# (Sec. 10). Only the lower-urgency player's list contains the higher-
	# urgency one — the higher-urgency player's own list omits it, so it never
	# yields the extra buffer.
	safety_neighbors_by_player = map(1:num_players) do i
		[j for j in 1:num_players if j != i && urgency_levels[j] > urgency_levels[i]]
	end

	# Group each player's strictly-higher-urgency neighbors by urgency level,
	# sorted ascending (nearest tier first, most-urgent last). The single
	# *highest*-urgency tier (last group) becomes an additional hard equality
	# constraint (`hard_neighbors_by_player`, via `safety_hard_violation`, at
	# the larger `urgency_clearance` distance); any remaining intermediate
	# tiers become ordered preference-constraint levels instead
	# (`preference_level_groups_by_player`). Every pair, regardless of tier
	# (including same-urgency peers, which never appear in either grouping
	# here — see `safety_neighbors_by_player` above), is *also* covered by the
	# urgency-agnostic `shared_pairwise_collision_avoidance` hard floor.
	# [2026-08-01] `urgency_top_as_preference` opt-in test mode: when true, the
	# top-tier group is *not* split off into `hard_neighbors_by_player` at all
	# — it stays in `preference_level_groups_by_player` (as its highest-
	# priority entry, since groups are ascending), reusing `safety_margin_
	# preference` (already generic over any neighbor list) instead of
	# `safety_hard_violation`. `hard_neighbors_by_player[i]` then comes back
	# empty, which `safety_hard_violation` already treats as a no-op.
	safety_level_groups_by_player = map(1:num_players) do i
		neighbors = safety_neighbors_by_player[i]
		levels_present = sort(unique(urgency_levels[j] for j in neighbors))
		[[j for j in neighbors if urgency_levels[j] == level] for level in levels_present]
	end
	hard_neighbors_by_player = map(safety_level_groups_by_player) do groups
		urgency_top_as_preference || isempty(groups) ? Int[] : last(groups)
	end
	preference_level_groups_by_player = map(safety_level_groups_by_player) do groups
		urgency_top_as_preference || isempty(groups) ? groups : groups[1:(end-1)]
	end

	shared_equality_constraint = function (z, θ)
		squared_violation.(shared_pairwise_collision_avoidance(z, θ))
	end

	player_equality_constraints = [
		function (z, θ)
			(; xs) = trajectory(z; player = i)
			(; initial_state) = unflatten_parameters(θ[Block(i)])

			initial_state_constraint = xs[1] - initial_state
			dynamics_constraints = mapreduce(vcat, 1:(length(xs)-1)) do t
				single_integrator_2d(z[Block(i)], t; Δt, state_dimension, control_dimension)
			end

			vcat(
				initial_state_constraint,
				dynamics_constraints,
				control_bound_violation(z, i),
				safety_hard_violation(z, i, hard_neighbors_by_player[i]),
			)
		end for i in 1:num_players
	]

	# [2026-07-31] `safety_as_preference` opt-in test mode: when true, the base
	# `safety_clearance` floor is dropped from the hard equality set entirely —
	# it moves into `preferences` instead, via `safety_clearance_preference`
	# below, as every player's innermost level. See that function's docstring.
	equality_constraints = if safety_as_preference
		player_equality_constraints
	else
		[
			(z, θ) -> vcat(player_equality_constraints[i](z, θ), shared_equality_constraint(z, θ))
			for i in 1:num_players
		]
	end

	# Preference ordering convention (see CLAUDE.md): [lowest priority, ..., highest priority].
	# Paper priority order (eq. 17): higher-urgency interference ≻ own target ≻ corridor.
	# Urgency-interference (minus the single highest-urgency tier, which lives in
	# the hard floor instead) is a genuine ordered *preference* stack (paper
	# eq. 13), above both goal and corridor — see
	# `preference_level_groups_by_player` above. Goal and corridor are no longer
	# separate ordered levels below that (see `goal_and_corridor_objective`) —
	# scalarized into one level instead, since a strict order between them
	# (either direction) let one categorically suppress the other.
	# [2026-08-03] `control_objective` sits below even that, as the absolute
	# lowest-priority level — a pure tie-breaker (not in the paper) that only
	# matters once every higher-priority level is already satisfied. Toggle
	# with `control_minimization`.
	preferences = [
		vcat(
			control_minimization ? [control_objective(; player = i)] : Function[],
			goal_and_corridor_objective(; player = i),
			[safety_margin_preference(; player = i, neighbors = group) for group in preference_level_groups_by_player[i]],
			safety_as_preference ? [safety_clearance_preference(; player = i)] : Function[],
		)
		for i in 1:num_players
	]
	is_prioritized_constraint = [
		vcat(
			control_minimization ? [false] : Bool[],
			false,
			fill(true, length(preference_level_groups_by_player[i])),
			safety_as_preference ? [true] : Bool[],
		)
		for i in 1:num_players
	]

	function build_goop_problem()
		@timeit TO "ParametricGOOP construction" begin
			ReducedGOOP.ParametricGOOP(
				dummy_primals,
				dummy_parameters;
				preferences,
				is_prioritized_constraint,
				equality_constraints,
				inequality_constraints = fill(nothing, num_players),
				shared_equality_constraint = nothing,
				shared_inequality_constraint = nothing,
			)
		end
	end

	problem = @timeit TO "preference and constraint construction" build_goop_problem()

	(; problem, flatten_parameters, unflatten_parameters, state_dimension, control_dimension)
end

# ── Experiment entry point ─────────────────────────────────────────────────────

function demo(;
	verbose = true,
	rng_seed = 1,
	debug = false,
	goop_version = :reduced, # :complete | :reduced | :quasi
	planning_horizon = 4,
	Δt = 0.1,
	safety_clearance = 0.6,
	urgency_clearance = 0.5,
	safety_as_preference = false,
	urgency_top_as_preference = true,
	control_minimization = true,
	v_max = 3.0,
	ϵ₀ = 0.1,
	max_inner_iters = 1000,
	η₀ = 5e-5,
	tsvd_threshold = 0.0,
	warmstart_speed_scale = nothing, # per-player scale on warmstart speed; defaults to 0.5 (of v_max) for every player
	linear_solver = :klu, # :svd (dense) or :klu (sparse); per Robotic_arm_receding.jl's defaults
	kkt_backend = :symbolics, # :symbolics or :fast_differentiation
	kkt_codegen = :fast_differentiation,
	fd_codegen_chunk_size = 128, # bounds RuntimeGeneratedFunction size for :fast_differentiation codegen
)
	reset_timer!(TO)
	@timeit TO "experiment setup" Random.seed!(rng_seed)

	# ── Scenario: paper Sec. 10, three-agent crossing-corridor toy example ─────
	num_players = 3
	urgency_levels = [1, 0, 0] # agent 1 = emergency robot; agents 2, 3 = routine, equal priority
	initial_states = [[-2.0, 0.0], [0.0, -2.2], [1.0, 2.0]]
	goal_positions = [[2.0, 0.0], [0.0, 2.0], [1.0, -2.0]]

	(; problem, flatten_parameters, state_dimension, control_dimension) = @timeit TO "problem setup" begin
		get_setup(
			num_players;
			urgency_levels,
			Δt,
			planning_horizon,
			v_max,
			safety_clearance,
			urgency_clearance,
			safety_as_preference,
			urgency_top_as_preference,
			control_minimization,
		)
	end

	kkt_generators = Dict(
		:complete => ReducedGOOP.generate_slacked_complete_kkt_system,
		:reduced  => ReducedGOOP.generate_slacked_reduced_kkt_system,
		:quasi    => ReducedGOOP.generate_slacked_quasi_kkt_system,
	)
	GOOP_kkt_generator = get(kkt_generators, goop_version, nothing)
	isnothing(GOOP_kkt_generator) && error("Unknown GOOP version: $(goop_version)")

	symbolic_backends = Dict(
		:symbolics => ReducedGOOP.SymbolicTracingUtils.SymbolicsBackend(),
		:fast_differentiation => ReducedGOOP.SymbolicTracingUtils.FastDifferentiationBackend(),
	)
	backend = get(symbolic_backends, kkt_backend, nothing)
	isnothing(backend) && error("Unknown KKT tracing backend: $(kkt_backend)")

	@info "Building KKT system for $(goop_version) hospital GOOP formulation ($(kkt_backend) backend, $(kkt_codegen) codegen)..."
	GOOP_kkt_system = @timeit TO "KKT construction" GOOP_kkt_generator(
		problem;
		backend,
		backend_options = (;),
		codegen = kkt_codegen,
		fd_codegen_chunk_size,
	)
	println("[Primal-Dual] KKT Dimension: ", GOOP_kkt_system.kkt_dimension)
	println("[Primal-Dual] variable Dimension: ", GOOP_kkt_system.variable_dimension)

	θ = @timeit TO "instance parameter construction" vcat(
		(
			flatten_parameters(; initial_state = initial_states[i], goal_position = goal_positions[i])
			for i in 1:num_players
		)...,
	)

	primal_dimension = (state_dimension + control_dimension) * planning_horizon
	speed_scale = something(warmstart_speed_scale, fill(0.5, num_players))
	z₀ = @timeit TO "warmstart construction" build_straight_line_warmstart(
		num_players,
		planning_horizon,
		initial_states,
		goal_positions,
		Δt;
		v_max,
		speed_scale,
	)

	options = ReducedGOOP.InteriorPointOptions(;
		tol = 3e-3,
		η₀,
		ϵ₀,
		max_inner_iters,
		max_outer_iters = 1,
		tightening_rate = 1.2,
		loosening_rate = 3.0,
		min_stepsize = 1e-20,
		linesearch = :backtracking,
		record_convergence = true,
		record_condition_number = (linear_solver == :svd),
		eta_retry_growth = 0.3,
		tsvd_threshold,
		use_marquardt_scaling = (linear_solver == :svd),
		linear_solver,
		verbose,
	)

	@info "Solving 3-agent hospital corridor game..."
	output = @timeit TO "solver invocation" ReducedGOOP.solve(
		ReducedGOOP.InteriorPoint(),
		GOOP_kkt_system,
		θ;
		z₀,
		options,
	)
	(; status, z, x, kkt_error, total_iters, kkt_error_history) = output
	println(
		"status = $(status), kkt_error = $(round(kkt_error; sigdigits = 4)), total_iters = $(total_iters)",
	)

	primal_x = x[1:sum(problem.primal_dims)] # `x` from InteriorPoint is primal++equality-duals (λ); see solver.jl's `x_dims`
	print_constraint_breakdown(problem, primal_x, θ, num_players)

	strategies = extract_player_strategies(x, num_players, primal_dimension, state_dimension, control_dimension)

	run_dir = @timeit TO "output directory setup" prepare_hospital_output_dir(debug)
	fig, _ = plot_hospital_trajectories(; strategy = strategies, initial_states, goal_positions, urgency_levels, safety_clearance, urgency_clearance)
	CairoMakie.save(joinpath(run_dir, "trajectories.pdf"), fig)
	if !isempty(kkt_error_history)
		convergence_fig, _ = plot_convergence_plot(;
			kkt_error_history = safe_log10_history(kkt_error_history),
			total_iters,
		)
		CairoMakie.save(joinpath(run_dir, "convergence.pdf"), convergence_fig)
	end
	JLD2.save_object(
		joinpath(run_dir, "solution.jld2"),
		Dict(
			"z" => z,
			"x" => x,
			"status" => status,
			"kkt_error" => kkt_error,
			"kkt_error_history" => kkt_error_history,
			"strategies" => strategies,
			"urgency_levels" => urgency_levels,
			"initial_states" => initial_states,
			"goal_positions" => goal_positions,
		),
	)
	println("Saved trajectory plot and solution to $(run_dir)")

	println("\nTiming summary:")
	show(TO)
	println()

	(; status, strategies, kkt_error, z, run_dir)
end

# ── Output / plotting helpers ──────────────────────────────────────────────────

function prepare_hospital_output_dir(debug)
	timestamp = Dates.format(Dates.now(), "yyyy-mm-ddTHH-MM-SS")
	run_dir = joinpath("data", "Hospital_open_loop", debug ? "debug" : "runs", timestamp)
	mkpath(run_dir)
	run_dir
end

function safe_log10_history(history)
	map(history) do value
		isfinite(value) && value > 0 ? log10(value) : NaN
	end
end

function plot_hospital_trajectories(; strategy, initial_states, goal_positions, urgency_levels, safety_clearance = nothing, urgency_clearance = nothing)
	num_players = length(strategy)
	palette = [:crimson, :dodgerblue, :seagreen, :darkorange, :purple]
	colors = palette[mod1.(1:num_players, length(palette))]

	figure = serif_figure()
	ax = CairoMakie.Axis(
		figure[1, 1];
		aspect = 1,
		xlabel = "x",
		ylabel = "y",
		xgridvisible = false,
		ygridvisible = false,
	)

	legend_handles = Any[]
	legend_labels = String[]
	for i in 1:num_players
		xs = strategy[i].xs
		trajectory_line = CairoMakie.scatterlines!(
			ax,
			[x[1] for x in xs],
			[x[2] for x in xs];
			color = colors[i],
			linewidth = 2,
		)
		CairoMakie.lines!(
			ax,
			[initial_states[i][1], goal_positions[i][1]],
			[initial_states[i][2], goal_positions[i][2]];
			color = colors[i],
			linestyle = :dash,
			linewidth = 1,
		)
		CairoMakie.scatter!(ax, CairoMakie.Point2f(initial_states[i]); markersize = 16, color = colors[i])
		CairoMakie.scatter!(
			ax,
			CairoMakie.Point2f(goal_positions[i]);
			markersize = 16,
			marker = :star5,
			color = colors[i],
		)
		push!(legend_handles, trajectory_line)
		push!(legend_labels, "Agent $(i) (urgency $(urgency_levels[i]))")
	end

	θ_circle = range(0, 2π; length = 100)

	if !isnothing(safety_clearance)
		"""
		Physical no-overlap safety circle per player, centered at their *current*
		position, radius = safety_clearance/2: two agents' safety circles touch
		exactly when their separation equals safety_clearance. `safety_clearance`
		is stored as the full pairwise gap (diameter-style, like
		`urgency_clearance`), not a per-agent radius — halving it here is purely
		a plotting convenience so each agent gets an equal-sized circle. This
		floor is *always* hard-enforced for every pair, regardless of urgency
		(`shared_pairwise_collision_avoidance`).
		"""
		circle_radius = safety_clearance / 2
		for i in 1:num_players
			current_position = strategy[i].xs[1]
			CairoMakie.lines!(
				ax,
				current_position[1] .+ circle_radius .* cos.(θ_circle),
				current_position[2] .+ circle_radius .* sin.(θ_circle);
				color = colors[i],
				linestyle = :dashdot,
				linewidth = 1,
			)
		end
	end

	if !isnothing(urgency_clearance)
		"""
		Urgency-interference circle per player, centered at their *current*
		position, radius = urgency_clearance/2 — same diameter-style halving as
		the safety circle above, purely for equal-sized plotting. Unlike the
		safety circle (uniform hard floor for every pair), this distance is
		directional/tier-dependent: hard only against each player's single
		highest-urgency neighbor (`safety_hard_violation`), and soft (`safety_
		margin_preference`) against every other higher-or-equal tier — so this
		circle should be read as "the distance this mechanism cares about", not
		as a uniform repulsion enforced identically against everyone.
		"""
		circle_radius = urgency_clearance / 2
		for i in 1:num_players
			current_position = strategy[i].xs[1]
			CairoMakie.lines!(
				ax,
				current_position[1] .+ circle_radius .* cos.(θ_circle),
				current_position[2] .+ circle_radius .* sin.(θ_circle);
				color = colors[i],
				linestyle = :dot,
				linewidth = 1,
			)
		end
	end

	if !isnothing(safety_clearance) || !isnothing(urgency_clearance)
		if !isnothing(safety_clearance)
			push!(legend_handles, CairoMakie.LineElement(; color = :gray, linestyle = :dashdot))
			push!(legend_labels, "Safety clearance")
		end
		if !isnothing(urgency_clearance)
			push!(legend_handles, CairoMakie.LineElement(; color = :gray, linestyle = :dot))
			push!(legend_labels, "Urgency clearance")
		end
	end

	CairoMakie.Legend(
		figure[1, 1],
		legend_handles,
		legend_labels;
		framevisible = false,
		tellheight = false,
		tellwidth = false,
		halign = :left,
		valign = :top,
	)

	(figure, ax)
end

# ── Internal utilities ─────────────────────────────────────────────────────────

function print_constraint_breakdown(problem, x, θ, num_players; io = stdout)
	"""
	Evaluate each player's equality-constraint residual (dynamics + control-bound +
	shared collision, all embedded via squared-violation) and preference-level
	values directly at the given (unconverged or converged) primal point. Unlike
	the aggregate KKT error, this identifies *which* constraint/objective is
	responsible for a large residual — e.g. distinguishing a `v_max` violation
	from an unsatisfied interference margin.
	"""
	x_block = BlockArray(collect(x), problem.primal_dims)
	θ_block = BlockArray(collect(θ), problem.parameter_dims)

	println(io, "\n--- Constraint/preference breakdown at reported solution ---")
	for i in 1:num_players
		residual = problem.equality_constraints[i](x_block, θ_block)
		println(io, "  player $(i) equality residual: ‖·‖ = $(round(norm(residual, 2); sigdigits = 4)), max|·| = $(round(maximum(abs.(residual)); sigdigits = 4))")
	end
	for i in 1:num_players
		for (level, (pref, is_constraint)) in enumerate(zip(problem.preferences[i], problem.is_prioritized_constraint[i]))
			value = pref(x_block, θ_block)
			tag = is_constraint ? "constraint, want ≥ 0" : "objective"
			println(io, "  player $(i) level $(level) [$(tag)]: $(round.(value; sigdigits = 4))")
		end
	end
	println(io, "---")
end

function extract_player_strategies(primal_solution, num_players, primal_dimension, state_dimension, control_dimension)
	map(1:num_players) do player_idx
		start_idx = primal_dimension * (player_idx - 1) + 1
		end_idx   = start_idx + primal_dimension - 1
		unflatten_trajectory(primal_solution[start_idx:end_idx], state_dimension, control_dimension)
	end
end

function build_straight_line_warmstart(
	num_players,
	planning_horizon,
	initial_states,
	goal_positions,
	Δt;
	v_max = Inf,
	speed_scale = ones(num_players),
)
	"""
	Constant-velocity warmstart toward each agent's goal; final control is zeroed.
	Speed is `v_max * speed_scale[i]` (a fixed nominal cruise speed, not derived
	from distance/time-to-goal then capped): for a short planning horizon the
	direct distance/time speed can be arbitrarily larger than `v_max`, and
	starting every agent's warmstart pinned right at the `v_max` boundary
	simultaneously is itself a likely source of the solver getting stuck
	fighting the (hard) speed-limit constraint at several timesteps at once.
	Using a nominal fraction of `v_max` keeps the warmstart comfortably feasible
	by construction. `speed_scale[i] = 1.0` for the top-urgency agent and lower
	(e.g. 0.5) for the rest is a reasonable default (see `demo`).
	"""
	warmstart = Float64[]
	for i in 1:num_players
		p0 = initial_states[i]
		g = goal_positions[i]
		direction = g .- p0
		distance = sqrt(sum(direction .^ 2))
		unit_direction = distance > 0 ? direction ./ distance : zeros(2)
		velocity = unit_direction .* v_max .* speed_scale[i]

		xs = [collect(p0)]
		for t in 1:(planning_horizon-1)
			push!(xs, single_integrator_2d_step(xs[t], velocity; Δt))
		end
		us = [collect(velocity) for _ in 1:planning_horizon]
		us[end] = zeros(2)

		for t in 1:planning_horizon
			append!(warmstart, xs[t])
			append!(warmstart, us[t])
		end
	end
	warmstart
end

end
