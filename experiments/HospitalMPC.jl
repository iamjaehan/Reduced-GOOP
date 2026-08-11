module HospitalMPC

#=
	Receding-horizon (MPC) wrapper around `Hospital.jl`'s single-shot 3-agent
	hospital-corridor solve. Each MPC step re-solves the same (horizon=4, Δt=0.1)
	problem from the agents' *current* true state, applies only the first
	planned control to advance the true state, and re-plans from there —
	standard closed-loop receding-horizon simulation.

	The GOOP problem and its compiled KKT system are built *once* and reused
	across every MPC step (only the parameter vector θ's initial_state entries
	change step to step), since (re)compiling the symbolic KKT system is by far
	the most expensive part of a single solve (order 15-20s here) and the
	problem structure itself never changes between steps.

	[2026-08-10] `run_mpc` is split into two reusable pieces so a Monte Carlo
	sweep (`HospitalMC.jl`) can reuse the same compiled KKT system across many
	trials instead of paying the ~15-30s symbolic compile per trial:
	- `build_hospital_mpc_context`: problem setup + KKT compile + solver
	  options (everything that only depends on scenario *structure* — player
	  count, urgency levels, dimensions — not on a specific initial/goal
	  position instance).
	- `run_closed_loop`: one closed-loop receding-horizon simulation given an
	  already-built context and a specific `initial_states`/`goal_positions`
	  instance. `save_step_outputs = false` skips the per-step PDF/JLD2/console
	  log (kept for `run_mpc`'s single-run diagnostics) for fast sweeps.
	`run_mpc` itself is unchanged externally — same signature, same files
	written — it's now a thin wrapper around these two.
=#

include(joinpath(@__DIR__, "Hospital.jl"))
using .Hospital
include(joinpath(@__DIR__, "export_dispatch_viz_json.jl"))

const DUAL_WARMSTART_MODES = (
	:primal_only,
	:equality_duals,
	:all_except_innermost_stationarity,
)

const PRIMAL_WARMSTART_MODES = (
	:shift,
	:straight_line,
)

"""
	default_scenario()

The 4-agent hospital-corridor scenario `run_mpc` solves by default (agent 1 =
emergency robot, agents 2/3 = mid-urgency routine tasks, agent 4 = lowest
urgency). Factored out so `HospitalMC.jl`'s Monte Carlo sweep can perturb the
same base `initial_states`/`goal_positions` that `run_mpc` uses, rather than
duplicating the numbers and risking drift.
"""
function default_scenario()
	num_players = 4
	urgency_levels = [2, 1, 1, 0] # agent 1 = emergency robot; agents 2, 3 = routine, equal priority
	initial_states = [[-2.0, 0.0], [0.0, -2.2], [0.3, 2.0], [2.0, 1.5]]
	goal_positions = [[2.0, 0.0], [0.0, 2.0], [0.3, -2.0], [-1.0, -1.0]]
	(; num_players, urgency_levels, initial_states, goal_positions)
end

"""
	build_hospital_mpc_context(; num_players, urgency_levels, Δt, planning_horizon, v_max,
		safety_clearance, urgency_clearance, safety_as_preference, urgency_top_as_preference,
		control_minimization, goop_version, max_inner_iters, verbose, linear_solver,
		kkt_backend, kkt_codegen, fd_codegen_chunk_size)

Build the GOOP problem, compile its KKT system, and assemble solver options —
everything that depends only on scenario *structure*, not on a specific
initial/goal position instance. This is the expensive (~15-30s) part of a
solve; build it once and reuse the returned context across every MPC step
(`run_mpc`) or every Monte Carlo trial (`HospitalMC.run_mc`).
"""
function build_hospital_mpc_context(;
	num_players,
	urgency_levels,
	Δt,
	planning_horizon,
	v_max,
	safety_clearance,
	urgency_clearance,
	safety_as_preference,
	urgency_top_as_preference,
	control_minimization,
	goop_version,
	max_inner_iters,
	verbose,
	linear_solver,
	kkt_backend,
	kkt_codegen,
	fd_codegen_chunk_size,
)
	(; problem, flatten_parameters, state_dimension, control_dimension) = Hospital.get_setup(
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

	kkt_generators = Dict(
		:complete => Hospital.ReducedGOOP.generate_slacked_complete_kkt_system,
		:reduced  => Hospital.ReducedGOOP.generate_slacked_reduced_kkt_system,
		:quasi    => Hospital.ReducedGOOP.generate_slacked_quasi_kkt_system,
	)
	GOOP_kkt_generator = get(kkt_generators, goop_version, nothing)
	isnothing(GOOP_kkt_generator) && error("Unknown GOOP version: $(goop_version)")

	symbolic_backends = Dict(
		:symbolics => Hospital.ReducedGOOP.SymbolicTracingUtils.SymbolicsBackend(),
		:fast_differentiation => Hospital.ReducedGOOP.SymbolicTracingUtils.FastDifferentiationBackend(),
	)
	backend = get(symbolic_backends, kkt_backend, nothing)
	isnothing(backend) && error("Unknown KKT tracing backend: $(kkt_backend)")

	@info "Building KKT system ($(kkt_backend) backend, $(kkt_codegen) codegen)..."
	GOOP_kkt_system = GOOP_kkt_generator(
		problem;
		backend,
		backend_options = (;),
		codegen = kkt_codegen,
		fd_codegen_chunk_size,
	)
	println("[MPC] KKT Dimension: ", GOOP_kkt_system.kkt_dimension)

	primal_dimension = (state_dimension + control_dimension) * planning_horizon

	options = Hospital.ReducedGOOP.InteriorPointOptions(;
		tol = 3e-3,
		η₀ = 5e-5,
		ϵ₀ = 0.1,
		max_inner_iters,
		max_outer_iters = 1,
		tightening_rate = 1.2,
		loosening_rate = 3.0,
		min_stepsize = 1e-20,
		linesearch = :backtracking,
		record_convergence = false,
		record_condition_number = false,
		eta_retry_growth = 0.3,
		tsvd_threshold = 0.0,
		use_marquardt_scaling = (linear_solver == :svd),
		linear_solver,
		verbose,
	)

	(;
		problem,
		flatten_parameters,
		GOOP_kkt_system,
		options,
		primal_dimension,
		state_dimension,
		control_dimension,
		num_players,
		planning_horizon,
		Δt,
		v_max,
	)
end

"""
	run_closed_loop(context; initial_states, goal_positions, urgency_levels, num_mpc_steps,
		warmstart_speed_scale = nothing, dual_warmstart = :primal_only, primal_warmstart = :shift,
		save_step_outputs = true, steps_dir = nothing, fixed_xlim = nothing, fixed_ylim = nothing,
		safety_clearance = nothing, urgency_clearance = nothing)

Run one closed-loop receding-horizon simulation using an already-built
`context` (`build_hospital_mpc_context`) and a specific `initial_states`/
`goal_positions` instance. Applies only the first planned control each step,
advances the true state, and re-plans from there.

When `save_step_outputs = true` (default), writes the same per-step
`step_*_plan.pdf`/`step_*.jld2`/`step_*_console.log` files under `steps_dir`
as before this function was split out of `run_mpc` (`steps_dir`,
`fixed_xlim`, `fixed_ylim`, `safety_clearance`, `urgency_clearance` are then
required). When `false`, only the numeric closed-loop trajectory is produced
— for fast Monte Carlo sweeps where per-step plots aren't needed.
"""
function run_closed_loop(
	context;
	initial_states,
	goal_positions,
	urgency_levels,
	num_mpc_steps,
	warmstart_speed_scale = nothing,
	dual_warmstart = :primal_only,
	primal_warmstart = :shift,
	save_step_outputs = true,
	steps_dir = nothing,
	fixed_xlim = nothing,
	fixed_ylim = nothing,
	safety_clearance = nothing,
	urgency_clearance = nothing,
)
	dual_warmstart in DUAL_WARMSTART_MODES || throw(
		ArgumentError(
			"Unknown dual_warmstart mode $(dual_warmstart); expected one of " *
			"$(join(DUAL_WARMSTART_MODES, ", ")).",
		),
	)
	primal_warmstart in PRIMAL_WARMSTART_MODES || throw(
		ArgumentError(
			"Unknown primal_warmstart mode $(primal_warmstart); expected one of " *
			"$(join(PRIMAL_WARMSTART_MODES, ", ")).",
		),
	)
	if save_step_outputs
		isnothing(steps_dir) && error("steps_dir is required when save_step_outputs=true.")
		isnothing(fixed_xlim) && error("fixed_xlim is required when save_step_outputs=true.")
		isnothing(fixed_ylim) && error("fixed_ylim is required when save_step_outputs=true.")
	end

	(;
		problem,
		flatten_parameters,
		GOOP_kkt_system,
		options,
		primal_dimension,
		state_dimension,
		control_dimension,
		num_players,
		planning_horizon,
		Δt,
		v_max,
	) = context

	total_equality_stationarity_dual_count =
		length(GOOP_kkt_system.all_equality_stationarity_dual_dims)
	selected_dual_count = if dual_warmstart === :primal_only
		0
	elseif dual_warmstart === :equality_duals
		length(GOOP_kkt_system.equality_constraint_dual_dims)
	else
		total_equality_stationarity_dual_count -
		length(GOOP_kkt_system.innermost_stationarity_dual_dims)
	end
	println(
		"[MPC] dual warm-start mode: $(dual_warmstart) " *
		"($(selected_dual_count)/$(total_equality_stationarity_dual_count) " *
		"equality/stationarity dual coordinates carried between steps)",
	)

	speed_scale = something(warmstart_speed_scale, fill(0.5, num_players))
	current_states = [collect(p) for p in initial_states]
	z₀ = Hospital.build_straight_line_warmstart(
		num_players,
		planning_horizon,
		initial_states,
		goal_positions,
		Δt;
		v_max,
		speed_scale,
	)

	closed_loop_positions = [[collect(initial_states[i])] for i in 1:num_players]
	closed_loop_controls = [Vector{Float64}[] for _ in 1:num_players]
	step_statuses = Symbol[]
	step_kkt_errors = Float64[]
	step_solve_hz = Float64[]

	z = z₀
	for step in 1:num_mpc_steps
		θ = vcat(
			(
				flatten_parameters(; initial_state = current_states[i], goal_position = goal_positions[i])
				for i in 1:num_players
			)...,
		)

		Hospital.reset_timer!(Hospital.TO)
		solve_time = @elapsed output = Hospital.ReducedGOOP.solve(
			Hospital.ReducedGOOP.InteriorPoint(),
			GOOP_kkt_system,
			θ;
			z₀ = z,
			options,
		)
		(; status, x, z, kkt_error) = output
		solve_hz = 1 / solve_time
		push!(step_statuses, status)
		push!(step_kkt_errors, kkt_error)
		push!(step_solve_hz, solve_hz)
		println(
			"[MPC step $(step)/$(num_mpc_steps)] status = $(status), kkt_error = $(round(kkt_error; sigdigits = 4)), solve_time = $(round(solve_time; sigdigits = 4))s ($(round(solve_hz; sigdigits = 4)) Hz)",
		)

		strategies = Hospital.extract_player_strategies(
			x,
			num_players,
			primal_dimension,
			state_dimension,
			control_dimension,
		)

		next_states = map(1:num_players) do i
			Hospital.single_integrator_2d_step(current_states[i], strategies[i].us[1]; Δt)
		end

		applied_controls = [collect(strategies[i].us[1]) for i in 1:num_players]
		for i in 1:num_players
			push!(closed_loop_positions[i], collect(next_states[i]))
			push!(closed_loop_controls[i], applied_controls[i])
		end

		if save_step_outputs
			step_tag_for_log = lpad(step, 3, '0')
			open(joinpath(steps_dir, "step_$(step_tag_for_log)_console.log"), "w") do io
				println(io, "MPC step $(step)/$(num_mpc_steps): status = $(status), kkt_error = $(kkt_error), solve_time = $(solve_time)s ($(solve_hz) Hz)")
				if status != :solved
					primal_x = x[1:sum(problem.primal_dims)]
					Hospital.print_constraint_breakdown(problem, primal_x, θ, num_players; io)
				end
				println(io, "\nTiming summary (this step's solve only -- reset before each step, so this is NOT cumulative):")
				show(io, Hospital.TO)
				println(io)
			end

			step_tag = lpad(step, 3, '0')
			Hospital.JLD2.save_object(
				joinpath(steps_dir, "step_$(step_tag).jld2"),
				Dict(
					"step" => step,
					"status" => status,
					"kkt_error" => kkt_error,
					"solve_time" => solve_time,
					"solve_hz" => solve_hz,
					"current_state" => current_states,
					"next_state" => next_states,
					"applied_control" => applied_controls,
					"planned_strategies" => strategies,
					"theta" => θ,
				),
			)

			step_fig, step_ax = Hospital.plot_hospital_trajectories(;
				strategy = strategies,
				initial_states = current_states,
				goal_positions,
				urgency_levels,
				safety_clearance,
				urgency_clearance,
			)
			Hospital.CairoMakie.xlims!(step_ax, fixed_xlim...)
			Hospital.CairoMakie.ylims!(step_ax, fixed_ylim...)
			Hospital.CairoMakie.save(joinpath(steps_dir, "step_$(step_tag)_plan.pdf"), step_fig)
		end

		shifted_primal = if primal_warmstart === :shift
			shift_and_extend_warmstart(
				strategies,
				next_states,
				goal_positions,
				Δt,
				v_max,
				planning_horizon,
				num_players,
				speed_scale,
			)
		else
			Hospital.build_straight_line_warmstart(
				num_players,
				planning_horizon,
				next_states,
				goal_positions,
				Δt;
				v_max,
				speed_scale,
			)
		end
		z = build_receding_warmstart(shifted_primal, z, GOOP_kkt_system, dual_warmstart)
		current_states = next_states
	end

	(; closed_loop_positions, closed_loop_controls, step_statuses, step_kkt_errors, step_solve_hz)
end

function run_mpc(;
	total_time = 5.0,
	Δt = 0.1,
	planning_horizon = 20,
	v_max = 1,
	safety_clearance = 0.5,
	urgency_clearance = 0.8,
	safety_as_preference = false, # [2026-07-31] opt-in test mode: see Hospital.jl's `safety_clearance_preference`
	urgency_top_as_preference = true, # [2026-08-01] default as of empirical test; see Hospital.jl's `hard_neighbors_by_player`
	control_minimization = false, # [2026-08-03] toggles the lowest-priority control_objective level on/off
	# :reduced is the default. Note: it hits a FastDifferentiation codegen bug
	# (UndefVarError on a numbered temp variable) once the number of preference
	# levels gets large enough — it recursively embeds each level's stationarity
	# into the next, and deep-enough recursion trips the bug. This wasn't an
	# issue once the highest-urgency interference tier moved into the hard floor
	# (dropping preference levels back down), but if levels grow again (more
	# urgency tiers, more agents), fall back to :quasi (same formulation with
	# drop_higher_order_terms=true, which prunes the deep terms responsible) or
	# :complete (bigger, flatter KKT system, converges worse here). See git
	# history around 2026-07-30.
	goop_version = :reduced,
	max_inner_iters = 100,
	verbose = false,
	debug = false,
	linear_solver = :klu, # :svd (dense) or :klu (sparse); per Robotic_arm_receding.jl's defaults
	kkt_backend = :symbolics, # :symbolics or :fast_differentiation
	kkt_codegen = :fast_differentiation,
	fd_codegen_chunk_size = 128, # bounds RuntimeGeneratedFunction size for :fast_differentiation codegen
	make_gif = true, # combine the per-step plan plots into an animated GIF after the run
	gif_fps = 10,
	warmstart_speed_scale = nothing, # per-player scale on warmstart speed; defaults to 0.5 (of v_max) for every player
	dual_warmstart = :primal_only,
	primal_warmstart = :shift,
)
	dual_warmstart in DUAL_WARMSTART_MODES || throw(
		ArgumentError(
			"Unknown dual_warmstart mode $(dual_warmstart); expected one of " *
			"$(join(DUAL_WARMSTART_MODES, ", ")).",
		),
	)
	primal_warmstart in PRIMAL_WARMSTART_MODES || throw(
		ArgumentError(
			"Unknown primal_warmstart mode $(primal_warmstart); expected one of " *
			"$(join(PRIMAL_WARMSTART_MODES, ", ")).",
		),
	)

	(; num_players, urgency_levels, initial_states, goal_positions) = default_scenario()

	num_mpc_steps = round(Int, total_time / Δt)
	num_mpc_steps > 0 || error("total_time / Δt must be at least 1.")

	context = build_hospital_mpc_context(;
		num_players,
		urgency_levels,
		Δt,
		planning_horizon,
		v_max,
		safety_clearance,
		urgency_clearance,
		safety_as_preference,
		urgency_top_as_preference,
		control_minimization,
		goop_version,
		max_inner_iters,
		verbose,
		linear_solver,
		kkt_backend,
		kkt_codegen,
		fd_codegen_chunk_size,
	)
	@info "Solving $(num_mpc_steps) MPC steps ($(total_time)s at Δt=$(Δt))..."

	run_dir = Hospital.prepare_hospital_output_dir(debug)
	steps_dir = joinpath(run_dir, "steps")
	mkpath(steps_dir)

	# Fixed axis limits (same across every saved figure) computed from the scenario's
	# known extent (start + goal positions, which never change across MPC steps), with
	# a margin — rather than reusing the first frame's auto-computed limits, which could
	# be too tight if a later frame's trajectory strays further out.
	all_points = vcat(initial_states, goal_positions)
	margin = 0.5
	fixed_xlim = (minimum(p[1] for p in all_points) - margin, maximum(p[1] for p in all_points) + margin)
	fixed_ylim = (minimum(p[2] for p in all_points) - margin, maximum(p[2] for p in all_points) + margin)

	(; closed_loop_positions, closed_loop_controls, step_statuses, step_kkt_errors, step_solve_hz) =
		run_closed_loop(
			context;
			initial_states,
			goal_positions,
			urgency_levels,
			num_mpc_steps,
			warmstart_speed_scale,
			dual_warmstart,
			primal_warmstart,
			save_step_outputs = true,
			steps_dir,
			fixed_xlim,
			fixed_ylim,
			safety_clearance,
			urgency_clearance,
		)

	fig, ax = plot_mpc_trajectories(; closed_loop_positions, initial_states, goal_positions, urgency_levels, safety_clearance, urgency_clearance)
	Hospital.CairoMakie.xlims!(ax, fixed_xlim...)
	Hospital.CairoMakie.ylims!(ax, fixed_ylim...)
	Hospital.CairoMakie.save(joinpath(run_dir, "mpc_trajectories.pdf"), fig)

	kkt_fig, _ = plot_kkt_error_history(step_kkt_errors, step_statuses)
	Hospital.CairoMakie.save(joinpath(run_dir, "kkt_error_history.pdf"), kkt_fig)

	hz_fig, _ = plot_solve_hz_history(step_solve_hz, step_statuses)
	Hospital.CairoMakie.save(joinpath(run_dir, "solve_hz_history.pdf"), hz_fig)

	Hospital.JLD2.save_object(
		joinpath(run_dir, "mpc_solution.jld2"),
		Dict(
			"closed_loop_positions" => closed_loop_positions,
			"closed_loop_controls" => closed_loop_controls,
			"step_statuses" => step_statuses,
			"step_kkt_errors" => step_kkt_errors,
			"step_solve_hz" => step_solve_hz,
			"initial_states" => initial_states,
			"goal_positions" => goal_positions,
			"urgency_levels" => urgency_levels,
			"Δt" => Δt,
			"total_time" => total_time,
			"dual_warmstart" => dual_warmstart,
		),
	)
	json = dispatch_viz_json(;
		dt = Δt,
		safety_clearance,
		urgency_clearance,
		urgency_levels,
		initial_states,
		goal_positions,
		statuses = step_statuses,
		positions = closed_loop_positions,
	)
	open(joinpath(run_dir, "trajectory_data.json"), "w") do f
		write(f, json)
	end

	println("Saved MPC closed-loop trajectory to $(run_dir) (per-step solves in $(steps_dir))")

	make_gif && _build_mpc_animation(steps_dir, run_dir; fps = gif_fps)

	(; closed_loop_positions, closed_loop_controls, step_statuses, step_kkt_errors, step_solve_hz, run_dir)
end

"""
	_build_mpc_animation(steps_dir, run_dir; fps = 3)

Combine the per-step `step_*_plan.pdf` plots already saved under `steps_dir`
into `run_dir/mpc_animation.gif`, without re-running the solver. Uses macOS's
`qlmanage` to rasterize each PDF to PNG and `ffmpeg` (palette-based, for
GIF-quality color) to assemble the sequence at `fps` frames per second.
"""
function _build_mpc_animation(steps_dir, run_dir; fps = 3)
	pdf_files = sort(filter(f -> endswith(f, "_plan.pdf"), readdir(steps_dir; join = true)))
	isempty(pdf_files) && return nothing

	frames_dir = mktempdir()
	for (i, pdf) in enumerate(pdf_files)
		run(pipeline(`qlmanage -t -s 800 -o $frames_dir $pdf`; stdout = devnull, stderr = devnull))
		mv(joinpath(frames_dir, basename(pdf) * ".png"), joinpath(frames_dir, "frame_$(lpad(i, 3, '0')).png"))
	end

	gif_path = joinpath(run_dir, "mpc_animation.gif")
	frame_pattern = joinpath(frames_dir, "frame_%03d.png")
	run(
		pipeline(
			`ffmpeg -y -framerate $fps -i $frame_pattern -vf "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" $gif_path`;
			stdout = devnull,
			stderr = devnull,
		),
	)
	println("Saved MPC animation ($(fps)Hz) to $(gif_path)")
	gif_path
end

"""
	build_receding_warmstart(shifted_primal, previous_z, kkt_system, mode)

Assemble the next MPC warm start (ported from `Robotic_arm_receding.jl`).
Primals are shifted separately (via `shift_and_extend_warmstart`); selected
equality and stationarity duals retain their existing flat coordinates from
the previous step's full solution `previous_z`. All other variables use the
same defaults as `ReducedGOOP.solve` (zero, with positive slacks/inequality
duals).
"""
function build_receding_warmstart(shifted_primal, previous_z, kkt_system, mode::Symbol)
	mode in DUAL_WARMSTART_MODES ||
		throw(ArgumentError("Unknown dual_warmstart mode $(mode)."))
	length(shifted_primal) == length(kkt_system.primal_dims) || throw(
		DimensionMismatch(
			"Shifted primal has length $(length(shifted_primal)); " *
			"expected $(length(kkt_system.primal_dims)).",
		),
	)
	length(previous_z) == kkt_system.variable_dimension || throw(
		DimensionMismatch(
			"Previous KKT point has length $(length(previous_z)); " *
			"expected $(kkt_system.variable_dimension).",
		),
	)

	mode === :primal_only && return copy(shifted_primal)

	T = promote_type(eltype(shifted_primal), eltype(previous_z))
	warmstart = zeros(T, kkt_system.variable_dimension)
	warmstart[kkt_system.preference_slack_dims] .= one(T)
	warmstart[kkt_system.interior_point_slack_dims] .= one(T)
	warmstart[kkt_system.inequality_constraint_dual_dims] .= one(T)
	warmstart[kkt_system.primal_dims] .= shifted_primal
	if mode === :equality_duals
		dims = kkt_system.equality_constraint_dual_dims
		warmstart[dims] .= previous_z[dims]
	else
		# Carry all equality/stationarity duals except those tied to the innermost level.
		dims = kkt_system.all_equality_stationarity_dual_dims
		warmstart[dims] .= previous_z[dims]
		warmstart[kkt_system.innermost_stationarity_dual_dims] .= zero(T)
	end
	warmstart
end

function shift_and_extend_warmstart(strategies, next_states, goal_positions, Δt, v_max, planning_horizon, num_players, speed_scale)
	"""
	Standard MPC warmstart: drop the just-applied first step, shift the rest of
	the previous plan up by one, and append one fresh tail point. The new tail
	point is not a "hold last control" — it heads toward the goal at
	`speed_scale[i] * v_max` (matching `Hospital.build_straight_line_warmstart`'s
	own nominal-speed convention), since holding the last (possibly stale,
	corridor/interference-shaped) control would drift away from the goal
	instead of continuing to approach it.
	"""
	warmstart = Float64[]
	for i in 1:num_players
		old_xs = strategies[i].xs
		old_us = strategies[i].us

		new_xs = Vector{Vector{Float64}}(undef, planning_horizon)
		new_us = Vector{Vector{Float64}}(undef, planning_horizon)

		new_xs[1] = collect(next_states[i])
		for t in 2:(planning_horizon-1)
			new_xs[t] = collect(old_xs[t+1])
		end
		for t in 1:(planning_horizon-2)
			new_us[t] = collect(old_us[t+1])
		end

		tail_direction = goal_positions[i] .- new_xs[planning_horizon-1]
		tail_distance = sqrt(sum(tail_direction .^ 2))
		tail_velocity = tail_distance > 0 ? tail_direction .* (speed_scale[i] * v_max / tail_distance) : zeros(2)
		new_us[planning_horizon-1] = tail_velocity
		new_xs[planning_horizon] = new_xs[planning_horizon-1] .+ Δt .* tail_velocity
		new_us[planning_horizon] = zeros(2)

		for t in 1:planning_horizon
			append!(warmstart, new_xs[t])
			append!(warmstart, new_us[t])
		end
	end
	warmstart
end

function plot_mpc_trajectories(; closed_loop_positions, initial_states, goal_positions, urgency_levels, safety_clearance = nothing, urgency_clearance = nothing)
	num_players = length(closed_loop_positions)
	palette = [:crimson, :dodgerblue, :seagreen, :darkorange, :purple]
	colors = palette[mod1.(1:num_players, length(palette))]

	figure = Hospital.serif_figure()
	ax = Hospital.CairoMakie.Axis(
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
		xs = closed_loop_positions[i]
		trajectory_line = Hospital.CairoMakie.scatterlines!(
			ax,
			[x[1] for x in xs],
			[x[2] for x in xs];
			color = colors[i],
			linewidth = 2,
		)
		Hospital.CairoMakie.lines!(
			ax,
			[initial_states[i][1], goal_positions[i][1]],
			[initial_states[i][2], goal_positions[i][2]];
			color = colors[i],
			linestyle = :dash,
			linewidth = 1,
		)
		Hospital.CairoMakie.scatter!(ax, Hospital.CairoMakie.Point2f(initial_states[i]); markersize = 16, color = colors[i])
		Hospital.CairoMakie.scatter!(
			ax,
			Hospital.CairoMakie.Point2f(goal_positions[i]);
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
		(most recent) closed-loop position, radius = safety_clearance/2 (see
		Hospital.jl). `safety_clearance` is the full pairwise gap (diameter-
		style, like `urgency_clearance`), not a per-agent radius — halving it
		here is purely a plotting convenience. This floor is always
		hard-enforced for every pair, regardless of urgency
		(`shared_pairwise_collision_avoidance`).
		"""
		circle_radius = safety_clearance / 2
		for i in 1:num_players
			current_position = closed_loop_positions[i][end]
			Hospital.CairoMakie.lines!(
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
		(most recent) closed-loop position, radius = urgency_clearance/2 — same
		diameter-style halving as the safety circle above. Unlike the safety
		circle (uniform hard floor for every pair), this distance is
		directional/tier-dependent: hard only against each player's single
		highest-urgency neighbor (`safety_hard_violation`), soft (`safety_
		margin_preference`) against every other higher-or-equal tier — read this
		circle as "the distance this mechanism cares about", not a uniform
		repulsion enforced identically against everyone.
		"""
		circle_radius = urgency_clearance / 2
		for i in 1:num_players
			current_position = closed_loop_positions[i][end]
			Hospital.CairoMakie.lines!(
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
			push!(legend_handles, Hospital.CairoMakie.LineElement(; color = :gray, linestyle = :dashdot))
			push!(legend_labels, "Safety clearance")
		end
		if !isnothing(urgency_clearance)
			push!(legend_handles, Hospital.CairoMakie.LineElement(; color = :gray, linestyle = :dot))
			push!(legend_labels, "Urgency clearance")
		end
	end

	Hospital.CairoMakie.Legend(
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

"""
	plot_kkt_error_history(step_kkt_errors, step_statuses)

`kkt_error` vs. MPC step, log-scaled (values span orders of magnitude across a
run — failed steps in particular can be 100-1000x a solved step's). Points are
colored by `step_statuses` (green = solved, red = failed) so convergence
trouble is visible at a glance without cross-referencing the console log.
"""
function plot_kkt_error_history(step_kkt_errors, step_statuses)
	figure = Hospital.serif_figure()
	ax = Hospital.CairoMakie.Axis(
		figure[1, 1];
		xlabel = "MPC step",
		ylabel = "kkt_error",
		yscale = log10,
		xgridvisible = false,
		ygridvisible = false,
	)

	steps = 1:length(step_kkt_errors)
	Hospital.CairoMakie.lines!(ax, steps, step_kkt_errors; color = (:gray, 0.5), linewidth = 1)
	colors = [status === :solved ? :seagreen : :crimson for status in step_statuses]
	Hospital.CairoMakie.scatter!(ax, steps, step_kkt_errors; color = colors, markersize = 8)

	legend_handles = [
		Hospital.CairoMakie.MarkerElement(; color = :seagreen, marker = :circle),
		Hospital.CairoMakie.MarkerElement(; color = :crimson, marker = :circle),
	]
	legend_labels = ["solved", "failed"]
	Hospital.CairoMakie.Legend(
		figure[1, 1],
		legend_handles,
		legend_labels;
		framevisible = false,
		tellheight = false,
		tellwidth = false,
		halign = :right,
		valign = :top,
	)

	(figure, ax)
end

"""
	plot_solve_hz_history(step_solve_hz, step_statuses)

Solve rate (1/solve_time, Hz) vs. MPC step, log-scaled (values span orders of
magnitude across a run — the first, compile-triggering step is ~0.03 Hz while
later warm-started solved steps can exceed 900 Hz). Points are colored by
`step_statuses` (green = solved, red = failed), mirroring
`plot_kkt_error_history`'s convention, so solve-time trouble can be read
alongside convergence trouble without cross-referencing the console log.
"""
function plot_solve_hz_history(step_solve_hz, step_statuses)
	figure = Hospital.serif_figure()
	ax = Hospital.CairoMakie.Axis(
		figure[1, 1];
		xlabel = "MPC step",
		ylabel = "solve rate (Hz)",
		yscale = log10,
		xgridvisible = false,
		ygridvisible = false,
	)

	steps = 1:length(step_solve_hz)
	Hospital.CairoMakie.lines!(ax, steps, step_solve_hz; color = (:gray, 0.5), linewidth = 1)
	colors = [status === :solved ? :seagreen : :crimson for status in step_statuses]
	Hospital.CairoMakie.scatter!(ax, steps, step_solve_hz; color = colors, markersize = 8)

	legend_handles = [
		Hospital.CairoMakie.MarkerElement(; color = :seagreen, marker = :circle),
		Hospital.CairoMakie.MarkerElement(; color = :crimson, marker = :circle),
	]
	legend_labels = ["solved", "failed"]
	Hospital.CairoMakie.Legend(
		figure[1, 1],
		legend_handles,
		legend_labels;
		framevisible = false,
		tellheight = false,
		tellwidth = false,
		halign = :right,
		valign = :top,
	)

	(figure, ax)
end

end
