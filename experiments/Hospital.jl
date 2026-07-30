module Hospital

#=
	Urgency-aware hospital corridor navigation, following:
	"Urgency-Aware Navigation for Emergency-Service Robotics via Ordered-Preference Games"
	(Sections 3-10). This is a first feasibility pass at the paper's 3-agent toy example
	(Sec. 10); the 4-agent extension (Sec. 11) reuses the same machinery.

	Deliberate simplifications vs. the paper (flagged so they can be revisited):
	- [2026-07-30] Urgency-interference avoidance is not a separate preference
	  level or a separate proxy cost — it *is* the physical safety constraint
	  (`hierarchical_safety_violation`), made asymmetric by urgency: a strictly-
	  lower-urgency neighbor is constrained to keep `safety_radius[i] +
	  safety_radius[j]` away from a higher-urgency one, but the higher-urgency
	  agent's own constraint set omits that neighbor entirely (it never yields);
	  same-urgency pairs remain mutual. All of a player's same-or-higher-urgency
	  neighbors are enforced *flat and simultaneously* — no internal tiering or
	  relative priority among them (tried and reverted; see git history around
	  2026-07-30 for the tiered-preference and hybrid variants that were tested
	  and found to let real collisions slip through, since anything expressed as
	  a GOOP preference-constraint level is negotiable/tradeable against other
	  soft objectives, not truly hard). This is a bigger deviation from the paper
	  than the other items below: interference is not prioritized above/below
	  anything in the preference hierarchy (paper eq. 13/16/17), it's folded
	  directly into the hard safety constraint.
	- Priority order (for the two preference levels) is corridor ≻ own target
	  (swapped vs. the paper's eq. 17 order of target ≻ corridor) — corridor-
	  following is intentionally prioritized above goal-reaching here.
	- Control set ‖u‖ ≤ v_max (paper eq. 4) is enforced as a hard equality-embedded
	  squared-violation term (same mechanism used for collision avoidance, not the
	  disabled `inequality_constraints` GOOP path) — exact at convergence, but only
	  approximately respected at unconverged intermediate iterates.
	- Nominal corridor region C_i is not specified numerically in the paper for this
	  scenario; here it defaults to the straight (infinite) line through the agent's
	  start and goal, and J_cor is the summed squared distance to that line (not
	  clamped to the start↔goal segment — see `corridor_objective`).
	- The safety radii r_i are not given numeric values in the paper's toy example;
	  reasonable defaults are chosen in `demo` and will likely need tuning (this
	  codebase's other experiments are known to be parameter-sensitive).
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
	safety_radius = fill(0.3, num_players),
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
		"Control-effort regularizer (matches Intersection.jl/robotic_arm_core.jl's convention): lowest-priority tie-breaker, not in the paper."
		function (z, _)
			(; us) = trajectory(z; player)
			sum(sum(u .^ 2) for u in us)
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

	function hierarchical_safety_violation(z, agent, neighbors)
		"""
		Single hard equality-embedded pairwise-distance constraint against *all*
		same-or-higher-urgency neighbors at once (see `safety_neighbors_by_player`
		below) — no internal tiering/priority among them, all enforced equally
		hard and simultaneously. This is a flat, non-negotiable constraint: a
		player cannot plan through a collision with any same-or-higher-urgency
		neighbor, period, regardless of what that costs its own goal/corridor
		objectives or how it stacks up against other neighbors at different
		urgency levels.
		"""
		isempty(neighbors) && return Any[]
		trajectory_i = trajectory(z; player = agent)
		horizon_len = length(trajectory_i.xs)
		mapreduce(vcat, neighbors) do j
			trajectory_j = trajectory(z; player = j)
			clearance_sq = (safety_radius[agent] + safety_radius[j])^2
			map(1:horizon_len) do t
				dist_sq = sum((trajectory_i.xs[t] .- trajectory_j.xs[t]) .^ 2)
				squared_violation(dist_sq - clearance_sq)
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

	# Neighbors each player is responsible for keeping `safety_radius[i] +
	# safety_radius[j]` away from: same-or-higher urgency only. For a same-
	# urgency pair this is mutual (both lists contain each other); for a
	# differing-urgency pair, only the lower-urgency player's list contains the
	# higher-urgency one — the higher-urgency player's own list omits it, so it
	# never yields.
	safety_neighbors_by_player = map(1:num_players) do i
		[j for j in 1:num_players if j != i && urgency_levels[j] >= urgency_levels[i]]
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
				hierarchical_safety_violation(z, i, safety_neighbors_by_player[i]),
			)
		end for i in 1:num_players
	]

	equality_constraints = [
		(z, θ) -> player_equality_constraints[i](z, θ)
		for i in 1:num_players
	]

	# Preference ordering convention (see CLAUDE.md): [lowest priority, ..., highest priority].
	# Paper priority order (eq. 17): higher-urgency interference ≻ own target ≻ corridor.
	# NOTE: urgency-interference is embedded directly into the hard safety
	# constraint (see `hierarchical_safety_violation` above), not a preference
	# level — so it does not appear here. Deliberately swapped vs. the paper
	# here too: corridor ≻ own target.
	preferences = [
		[goal_objective(; player = i), corridor_objective(; player = i)]
		for i in 1:num_players
	]
	is_prioritized_constraint = [[false, false] for _ in 1:num_players]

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
	safety_radius = fill(0.3, 3),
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
			safety_radius,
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
	fig, _ = plot_hospital_trajectories(; strategy = strategies, initial_states, goal_positions, urgency_levels, safety_radius)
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

function plot_hospital_trajectories(; strategy, initial_states, goal_positions, urgency_levels, safety_radius = nothing)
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

	if !isnothing(safety_radius)
		"""
		Physical no-overlap safety circle per player, centered at their *current*
		position, radius = safety_radius[i] — this is the `hierarchical_safety_
		violation` clearance: two agents' safety circles touch exactly when their
		separation equals safety_radius[i] + safety_radius[j]. Whether that
		clearance is actually *enforced* for a given ordered pair depends on
		urgency (see `hierarchical_safety_violation`); the circle itself is drawn
		for every agent regardless.
		"""
		θ_circle = range(0, 2π; length = 100)
		for i in 1:num_players
			current_position = strategy[i].xs[1]
			CairoMakie.lines!(
				ax,
				current_position[1] .+ safety_radius[i] .* cos.(θ_circle),
				current_position[2] .+ safety_radius[i] .* sin.(θ_circle);
				color = colors[i],
				linestyle = :dashdot,
				linewidth = 1,
			)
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

function print_constraint_breakdown(problem, x, θ, num_players)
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

	println("\n--- Constraint/preference breakdown at reported solution ---")
	for i in 1:num_players
		residual = problem.equality_constraints[i](x_block, θ_block)
		println("  player $(i) equality residual: ‖·‖ = $(round(norm(residual, 2); sigdigits = 4)), max|·| = $(round(maximum(abs.(residual)); sigdigits = 4))")
	end
	for i in 1:num_players
		for (level, (pref, is_constraint)) in enumerate(zip(problem.preferences[i], problem.is_prioritized_constraint[i]))
			value = pref(x_block, θ_block)
			tag = is_constraint ? "constraint, want ≥ 0" : "objective"
			println("  player $(i) level $(level) [$(tag)]: $(round.(value; sigdigits = 4))")
		end
	end
	println("---")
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
