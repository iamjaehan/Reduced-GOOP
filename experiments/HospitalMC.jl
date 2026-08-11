module HospitalMC

#=
	Monte Carlo sweep over Hospital MPC initial/goal-position perturbations.
	Reuses `HospitalMPC.default_scenario()`'s 4-agent scenario as the
	perturbation center, and builds the GOOP KKT system *once*
	(`HospitalMPC.build_hospital_mpc_context`), reusing it across every trial
	— only the perturbed θ (initial_state/goal_position per player) changes
	between trials, so the ~15-30s symbolic compile happens once for the whole
	sweep rather than once per trial.

	Per trial, per agent, records:
	- `arrival_time`: first `Δt · step` at which `‖position - goal‖ <
	  arrival_radius` (threshold-crossing on the closed-loop trajectory), or
	  `missing` if the agent never gets within `arrival_radius` of its
	  (possibly noise-shifted) goal during `total_time`.
	- `straight_line_time`: `max(‖goal - initial_state‖ - arrival_radius, 0) /
	  v_max` — the unobstructed straight-line lower bound, adjusted by
	  `arrival_radius` so it's measured on the same "close enough" basis as
	  `arrival_time` (see `trial_metrics`'s docstring for why this adjustment
	  matters).
	- `min_pairwise_distance`: minimum, over the whole trial, of this agent's
	  distance to every other agent — used for the safety-violation rate
	  (`min_pairwise_distance < safety_clearance`).

	Trial output is numeric-only (no per-step PDF/GIF) for sweep speed; replay
	any specific perturbed instance through `HospitalMPC.run_mpc` (passing its
	`initial_states`/`goal_positions` — not currently exposed as `run_mpc`
	kwargs, so patch that in if a specific trial needs full visualization)
	if a specific trial needs full visualization.
=#

include(joinpath(@__DIR__, "HospitalMPC.jl"))
using .HospitalMPC
using .HospitalMPC: Hospital
using Random, Statistics, Dates, JLD2

"""
	perturb_scenario(rng, initial_states, goal_positions; noise_std)

Independently perturb every player's initial position and goal position by
i.i.d. `Normal(0, noise_std)` noise on each coordinate.
"""
function perturb_scenario(rng, initial_states, goal_positions; noise_std)
	perturbed_initial = [p .+ noise_std .* randn(rng, 2) for p in initial_states]
	perturbed_goal = [g .+ noise_std .* randn(rng, 2) for g in goal_positions]
	(; initial_states = perturbed_initial, goal_positions = perturbed_goal)
end

"""
	trial_metrics(closed_loop_positions, initial_states, goal_positions, Δt, v_max; arrival_radius)

Per agent: `arrival_time` (`Δt` times the first step at which the agent comes
within `arrival_radius` of its goal, or `missing` if it never does),
`straight_line_time` (unobstructed straight-line lower bound, adjusted by
`arrival_radius` — see below), and `min_pairwise_distance` (minimum distance
to any other agent over the whole trial, for the safety-violation check).

`straight_line_time` uses `max(distance - arrival_radius, 0) / v_max`, not
the raw `distance / v_max`: `arrival_time` is measured against the same
`arrival_radius` tolerance (an agent counts as "arrived" once within
`arrival_radius` of its goal, not only exactly at it), so the baseline it's
compared against must give the same credit — otherwise `time_inflation_ratio`
picks up a spurious sub-1.0 bias for agents with little/no real disturbance
(confirmed empirically: without this adjustment, the top-urgency agent's
ratio came out at ~0.98 on average, which is impossible under `‖u‖ ≤ v_max`
except for this measurement artifact).
"""
function trial_metrics(closed_loop_positions, initial_states, goal_positions, Δt, v_max; arrival_radius)
	num_players = length(closed_loop_positions)
	num_steps = length(closed_loop_positions[1]) # includes step 0 (initial state)

	arrival_times = Vector{Union{Float64, Missing}}(undef, num_players)
	straight_line_times = Vector{Float64}(undef, num_players)
	min_pairwise_distances = fill(Inf, num_players)

	for i in 1:num_players
		goal = goal_positions[i]
		distance = sqrt(sum((goal .- initial_states[i]) .^ 2))
		straight_line_times[i] = max(distance - arrival_radius, 0.0) / v_max

		arrival_step = findfirst(closed_loop_positions[i]) do p
			sqrt(sum((p .- goal) .^ 2)) < arrival_radius
		end
		arrival_times[i] = isnothing(arrival_step) ? missing : (arrival_step - 1) * Δt
	end

	for t in 1:num_steps
		for i in 1:num_players, j in (i+1):num_players
			d = sqrt(sum((closed_loop_positions[i][t] .- closed_loop_positions[j][t]) .^ 2))
			min_pairwise_distances[i] = min(min_pairwise_distances[i], d)
			min_pairwise_distances[j] = min(min_pairwise_distances[j], d)
		end
	end

	(; arrival_times, straight_line_times, min_pairwise_distances)
end

"""
	run_mc(; num_trials = 20, noise_std = 0.2, total_time = 8.0, Δt = 0.1,
		planning_horizon = 20, arrival_radius = 0.15, rng_seed = 1, kwargs...)

Monte Carlo sweep: `num_trials` closed-loop MPC solves, each with
`HospitalMPC.default_scenario()`'s `initial_states`/`goal_positions`
independently perturbed by `Normal(0, noise_std)` noise per coordinate. The
GOOP KKT system is built once and reused across every trial. `kwargs...` are
forwarded to `HospitalMPC.build_hospital_mpc_context` (e.g.
`safety_clearance`, `urgency_clearance`, `v_max`, `goop_version`,
`linear_solver`).

Returns `(; rows, trial_trajectories, run_dir)`: `rows` has one entry per
(trial, agent) — `trial`, `agent`, `urgency_level` (this run's actual value,
which may be a uniform override), `nominal_urgency_level` (each agent's real
urgency tier from `HospitalMPC.default_scenario()`, regardless of what
`urgency_levels` this run actually used — lets a same-level baseline still be
grouped/compared against a differentiated run's tiers), `trial_status`,
`n_failed_steps`, `arrival_time`, `straight_line_time`,
`time_inflation_ratio`, `min_pairwise_distance`, `safety_violated`.
`trial_trajectories` holds each trial's raw closed-loop positions/statuses and
perturbed initial/goal positions for later inspection. Also prints
`summarize_mc`'s per-urgency-level table and saves everything to
`data/Hospital_open_loop/mc/<timestamp>/mc_results.jld2`.
"""
function run_mc(;
	num_trials = 20,
	noise_std = 0.2,
	total_time = 8.0,
	Δt = 0.1,
	planning_horizon = 20,
	v_max = 1,
	safety_clearance = 0.5,
	urgency_clearance = 0.8,
	safety_as_preference = false,
	urgency_top_as_preference = true,
	control_minimization = false,
	goop_version = :reduced,
	max_inner_iters = 100,
	linear_solver = :klu,
	kkt_backend = :symbolics,
	kkt_codegen = :fast_differentiation,
	fd_codegen_chunk_size = 128,
	warmstart_speed_scale = nothing,
	dual_warmstart = :primal_only,
	primal_warmstart = :shift,
	arrival_radius = 0.15,
	rng_seed = 1,
	verbose = false,
	urgency_levels = nothing, # override `HospitalMPC.default_scenario()`'s urgency_levels, e.g. to run a same-level (no-priority) baseline
)
	dual_warmstart in HospitalMPC.DUAL_WARMSTART_MODES || throw(
		ArgumentError(
			"Unknown dual_warmstart mode $(dual_warmstart); expected one of " *
			"$(join(HospitalMPC.DUAL_WARMSTART_MODES, ", ")).",
		),
	)
	primal_warmstart in HospitalMPC.PRIMAL_WARMSTART_MODES || throw(
		ArgumentError(
			"Unknown primal_warmstart mode $(primal_warmstart); expected one of " *
			"$(join(HospitalMPC.PRIMAL_WARMSTART_MODES, ", ")).",
		),
	)

	scenario = HospitalMPC.default_scenario()
	num_players = scenario.num_players
	initial_states = scenario.initial_states
	goal_positions = scenario.goal_positions
	urgency_levels = something(urgency_levels, scenario.urgency_levels)
	length(urgency_levels) == num_players ||
		error("urgency_levels must have $(num_players) entries (one per player).")
	num_mpc_steps = round(Int, total_time / Δt)
	num_mpc_steps > 0 || error("total_time / Δt must be at least 1.")

	context = HospitalMPC.build_hospital_mpc_context(;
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
	@info "Running $(num_trials) MC trials ($(num_mpc_steps) MPC steps each, noise_std=$(noise_std))..."

	rng = Random.MersenneTwister(rng_seed)

	rows = NamedTuple[]
	trial_trajectories = Vector{Any}(undef, num_trials)

	for trial in 1:num_trials
		perturbed = perturb_scenario(rng, initial_states, goal_positions; noise_std)
		trial_initial = perturbed.initial_states
		trial_goal = perturbed.goal_positions

		result = HospitalMPC.run_closed_loop(
			context;
			initial_states = trial_initial,
			goal_positions = trial_goal,
			urgency_levels,
			num_mpc_steps,
			warmstart_speed_scale,
			dual_warmstart,
			primal_warmstart,
			save_step_outputs = false,
		)

		(; closed_loop_positions, step_statuses) = result
		trial_trajectories[trial] = (;
			closed_loop_positions,
			step_statuses,
			initial_states = trial_initial,
			goal_positions = trial_goal,
		)

		(; arrival_times, straight_line_times, min_pairwise_distances) =
			trial_metrics(closed_loop_positions, trial_initial, trial_goal, Δt, v_max; arrival_radius)

		n_failed = count(!=(:solved), step_statuses)
		trial_status = n_failed == 0 ? :solved : :had_failed_steps

		for i in 1:num_players
			push!(rows, (;
				trial,
				agent = i,
				urgency_level = urgency_levels[i],
				nominal_urgency_level = scenario.urgency_levels[i],
				trial_status,
				n_failed_steps = n_failed,
				arrival_time = arrival_times[i],
				straight_line_time = straight_line_times[i],
				time_inflation_ratio = ismissing(arrival_times[i]) ? missing : arrival_times[i] / straight_line_times[i],
				min_pairwise_distance = min_pairwise_distances[i],
				safety_violated = min_pairwise_distances[i] < safety_clearance,
				violation_depth = max(0.0, safety_clearance - min_pairwise_distances[i]),
			))
		end

		worst_min_distance = minimum(min_pairwise_distances)
		println(
			"[MC trial $(trial)/$(num_trials)] status = $(trial_status) " *
			"($(n_failed)/$(num_mpc_steps) steps failed), " *
			"min_pairwise_distance = $(round(worst_min_distance; sigdigits = 4)) " *
			"(safety_clearance = $(safety_clearance))",
		)
	end

	run_dir = joinpath("data", "Hospital_open_loop", "mc", Dates.format(Dates.now(), "yyyy-mm-ddTHH-MM-SS"))
	mkpath(run_dir)
	JLD2.save_object(
		joinpath(run_dir, "mc_results.jld2"),
		Dict(
			"rows" => rows,
			"trial_trajectories" => trial_trajectories,
			"num_trials" => num_trials,
			"noise_std" => noise_std,
			"total_time" => total_time,
			"Δt" => Δt,
			"arrival_radius" => arrival_radius,
			"safety_clearance" => safety_clearance,
			"urgency_clearance" => urgency_clearance,
			"urgency_levels" => urgency_levels,
			"base_initial_states" => initial_states,
			"base_goal_positions" => goal_positions,
		),
	)
	println("Saved MC results to $(run_dir)")

	summarize_mc(rows; safety_clearance)

	summary_fig = plot_mc_summary(rows; safety_clearance, urgency_clearance)
	Hospital.CairoMakie.save(joinpath(run_dir, "mc_summary.pdf"), summary_fig)
	println("Saved MC summary plot to $(joinpath(run_dir, "mc_summary.pdf"))")

	(; rows, trial_trajectories, run_dir)
end

"""
	summarize_mc(rows; safety_clearance, group_by = :urgency_level)

Print a compact per-group table: arrival rate, mean/median time-inflation
ratio (`arrival_time / straight_line_time`, solved arrivals only), and
safety-constraint violation *depth* (`max(0, safety_clearance -
min_pairwise_distance)`) rather than a raw violation count/rate — the hard
`safety_clearance` constraint is only solved to the interior-point `tol`, so
it sitting fractionally below the boundary is expected whenever it's active;
what matters is whether that shortfall is negligible (near 0) or a real
breach (a meaningful fraction of `safety_clearance`). Time inflation is the
primary "did higher-urgency agents get disturbed less" signal — a
well-behaved priority ordering should show it *decreasing* with urgency
level.

`group_by` defaults to `:urgency_level`; pass `:agent` instead for a
same-level (no-priority) baseline run, where every row's `urgency_level` is
identical and grouping by it would collapse everything into one row.
"""
function summarize_mc(rows; safety_clearance, group_by::Symbol = :urgency_level)
	groups = sort(unique(getproperty(r, group_by) for r in rows); rev = true)
	num_trials = length(unique(r.trial for r in rows))
	println("\n--- MC summary ($(num_trials) trials, grouped by $(group_by)) ---")
	println(
		rpad(string(group_by), 9), rpad("n", 5), rpad("arrived", 10),
		rpad("mean infl.", 12), rpad("median infl.", 14),
		rpad("max viol. depth", 17), "mean viol. depth",
	)
	for group in groups
		level_rows = filter(r -> getproperty(r, group_by) == group, rows)
		arrived = filter(r -> !ismissing(r.time_inflation_ratio), level_rows)
		inflations = Float64[r.time_inflation_ratio for r in arrived]
		depths = Float64[max(0.0, safety_clearance - r.min_pairwise_distance) for r in level_rows]
		violated_depths = filter(>(0), depths)
		mean_infl_str = isempty(inflations) ? "n/a" : string(round(mean(inflations); sigdigits = 4))
		median_infl_str = isempty(inflations) ? "n/a" : string(round(median(inflations); sigdigits = 4))
		max_depth_str = string(round(maximum(depths); sigdigits = 4))
		mean_depth_str = isempty(violated_depths) ? "n/a (0 violations)" : string(round(mean(violated_depths); sigdigits = 4)) * " (over $(length(violated_depths))/$(length(level_rows)) violated)"
		println(
			rpad(string(group), 9),
			rpad(string(length(level_rows)), 5),
			rpad("$(length(arrived))/$(length(level_rows))", 10),
			rpad(mean_infl_str, 12),
			rpad(median_infl_str, 14),
			rpad(max_depth_str, 17),
			mean_depth_str,
		)
	end
	println("(groups sorted descending; inflation = arrival_time / straight_line_time, lower = less disturbed;")
	println(" viol. depth = max(0, safety_clearance - min_pairwise_distance); safety_clearance = $(safety_clearance);")
	println(" depth near 0 ⇒ constraint boundary just barely active, not a real breach)")
	println("---")
end

"""
	plot_mc_summary(rows; safety_clearance, urgency_clearance, group_by = :urgency_level)

Two-panel violin summary of an MC sweep, grouped by `group_by` (ascending
left to right):
- left — `time_inflation_ratio` (arrival_time / straight_line_time, solved
  arrivals only; 1.0 = no disturbance, higher = more disturbed) — the
  "yielding degree" per group.
- right — `min_pairwise_distance` per (trial, agent), with dashed reference
  lines at `safety_clearance` (hard floor, every pair) and `urgency_clearance`
  (the larger, tier-dependent give-way distance — hard against a player's
  single highest-urgency neighbor, soft against the rest; see Hospital.jl's
  `safety_hard_violation`/`safety_margin_preference`) — visualizes how close
  each group's worst approach gets to either threshold. Deliberately plots the
  raw distance (not violation depth) against the thresholds, since a violin
  of `max(0, clearance - distance)` would be dominated by the zero mass from
  non-violating trials and hide the shape of how tightly each group hugs the
  boundary.

`group_by` defaults to `:urgency_level`; pass `:agent` instead for a
same-level (no-priority) baseline run, where every row's `urgency_level` is
identical and grouping by it would collapse everything into a single violin.
"""
function plot_mc_summary(rows; safety_clearance, urgency_clearance, group_by::Symbol = :urgency_level)
	groups = sort(unique(getproperty(r, group_by) for r in rows)) # ascending, left-to-right
	group_to_x = Dict(group => i for (i, group) in enumerate(groups))
	xticklabels = string.(groups)
	xlabel = replace(string(group_by), "_" => " ")

	fig = Hospital.serif_figure(; size = (900, 420))

	arrived = filter(r -> !ismissing(r.time_inflation_ratio), rows)
	ax1 = Hospital.CairoMakie.Axis(
		fig[1, 1];
		title = "Time inflation (yielding degree)",
		xlabel = xlabel,
		ylabel = "arrival_time / straight_line_time",
		xticks = (1:length(groups), xticklabels),
		xgridvisible = false,
	)
	Hospital.CairoMakie.violin!(
		ax1,
		[group_to_x[getproperty(r, group_by)] for r in arrived],
		Float64[r.time_inflation_ratio for r in arrived],
	)
	Hospital.CairoMakie.hlines!(ax1, [1.0]; color = (:gray, 0.6), linestyle = :dash, linewidth = 1)

	ax2 = Hospital.CairoMakie.Axis(
		fig[1, 2];
		title = "Min pairwise distance vs. clearance thresholds",
		xlabel = xlabel,
		ylabel = "min pairwise distance",
		xticks = (1:length(groups), xticklabels),
		xgridvisible = false,
	)
	Hospital.CairoMakie.violin!(
		ax2,
		[group_to_x[getproperty(r, group_by)] for r in rows],
		Float64[r.min_pairwise_distance for r in rows],
	)
	Hospital.CairoMakie.hlines!(ax2, [safety_clearance]; color = :crimson, linestyle = :dash, linewidth = 1)
	Hospital.CairoMakie.hlines!(ax2, [urgency_clearance]; color = :darkorange, linestyle = :dot, linewidth = 1.5)
	Hospital.CairoMakie.ylims!(ax2; low = 0) # anchor at 0 rather than auto-tight-cropping around the data, so violation depth isn't visually exaggerated

	Hospital.CairoMakie.Legend(
		fig[2, 1:2],
		[
			Hospital.CairoMakie.LineElement(; color = (:gray, 0.6), linestyle = :dash),
			Hospital.CairoMakie.LineElement(; color = :crimson, linestyle = :dash),
			Hospital.CairoMakie.LineElement(; color = :darkorange, linestyle = :dot),
		],
		["no disturbance (ratio = 1)", "safety_clearance", "urgency_clearance"];
		orientation = :horizontal,
		framevisible = false,
		tellwidth = false,
	)

	fig
end

"""
	plot_mc_comparison(rows; safety_clearance, urgency_clearance, group_by = :nominal_urgency_level,
		condition_key = :condition, condition_order, condition_labels)

Two-panel *dodged* violin comparison across two conditions tagged in `rows`
by `condition_key` (see `compare_priority_mc`), grouped along the x-axis by
`group_by` (defaults to `nominal_urgency_level`, so a same-level baseline's
rows still land in each agent's *real* urgency-tier bucket and sit side by
side with the differentiated run's violins for that same tier). Same two
panels as `plot_mc_summary` (time inflation, min pairwise distance vs.
clearance thresholds), but each x position now holds one violin per
condition instead of one.
"""
function plot_mc_comparison(
	rows;
	safety_clearance,
	urgency_clearance,
	group_by::Symbol = :nominal_urgency_level,
	condition_key::Symbol = :condition,
	condition_order,
	condition_labels,
)
	length(condition_order) == 2 || error("plot_mc_comparison expects exactly 2 conditions.")
	groups = sort(unique(getproperty(r, group_by) for r in rows))
	group_to_x = Dict(group => i for (i, group) in enumerate(groups))
	xticklabels = string.(groups)
	xlabel = replace(string(group_by), "_" => " ")
	condition_to_dodge = Dict(condition_order[1] => 1, condition_order[2] => 2)
	colors = [:steelblue, :indianred]

	fig = Hospital.serif_figure(; size = (950, 460))

	arrived = filter(r -> !ismissing(r.time_inflation_ratio), rows)
	ax1 = Hospital.CairoMakie.Axis(
		fig[1, 1];
		title = "Time inflation (yielding degree)",
		xlabel = xlabel,
		ylabel = "arrival_time / straight_line_time",
		xticks = (1:length(groups), xticklabels),
		xgridvisible = false,
	)
	Hospital.CairoMakie.violin!(
		ax1,
		[group_to_x[getproperty(r, group_by)] for r in arrived],
		Float64[r.time_inflation_ratio for r in arrived];
		dodge = [condition_to_dodge[getproperty(r, condition_key)] for r in arrived],
		color = [colors[condition_to_dodge[getproperty(r, condition_key)]] for r in arrived],
	)
	Hospital.CairoMakie.hlines!(ax1, [1.0]; color = (:gray, 0.6), linestyle = :dash, linewidth = 1)

	ax2 = Hospital.CairoMakie.Axis(
		fig[1, 2];
		title = "Min pairwise distance vs. clearance thresholds",
		xlabel = xlabel,
		ylabel = "min pairwise distance",
		xticks = (1:length(groups), xticklabels),
		xgridvisible = false,
	)
	Hospital.CairoMakie.violin!(
		ax2,
		[group_to_x[getproperty(r, group_by)] for r in rows],
		Float64[r.min_pairwise_distance for r in rows];
		dodge = [condition_to_dodge[getproperty(r, condition_key)] for r in rows],
		color = [colors[condition_to_dodge[getproperty(r, condition_key)]] for r in rows],
	)
	Hospital.CairoMakie.hlines!(ax2, [safety_clearance]; color = :crimson, linestyle = :dash, linewidth = 1)
	Hospital.CairoMakie.hlines!(ax2, [urgency_clearance]; color = :darkorange, linestyle = :dot, linewidth = 1.5)
	Hospital.CairoMakie.ylims!(ax2; low = 0)

	Hospital.CairoMakie.Legend(
		fig[2, 1:2],
		[
			Hospital.CairoMakie.PolyElement(; color = colors[1]),
			Hospital.CairoMakie.PolyElement(; color = colors[2]),
			Hospital.CairoMakie.LineElement(; color = (:gray, 0.6), linestyle = :dash),
			Hospital.CairoMakie.LineElement(; color = :crimson, linestyle = :dash),
			Hospital.CairoMakie.LineElement(; color = :darkorange, linestyle = :dot),
		],
		[condition_labels[1], condition_labels[2], "no disturbance (ratio = 1)", "safety_clearance", "urgency_clearance"];
		orientation = :horizontal,
		framevisible = false,
		tellwidth = false,
		nbanks = 2,
	)

	fig
end

"""
	compare_priority_mc(; num_trials = 50, rng_seed = 1, safety_clearance = 0.4,
		urgency_clearance = 0.8, noise_std = 0.2, total_time = 8.0, kwargs...)

Run two MC sweeps of `num_trials` each, sharing `rng_seed` (so both see the
same perturbed initial/goal positions — the only thing that differs between
them is urgency structure):
- **with priority**: `HospitalMPC.default_scenario()`'s real urgency levels
  (`[2, 1, 1, 0]`).
- **no priority**: every agent at the same uniform level, so no
  urgency-interference preference level exists for anyone — only the base
  hard `safety_clearance` floor and each agent's own task objective remain
  (`Hospital.get_setup`'s `safety_neighbors_by_player` requires a *strictly*
  higher-urgency neighbor to produce any interference term at all).

Both sweeps' rows are tagged by `nominal_urgency_level` (each agent's real
tier, independent of which `urgency_levels` was actually solved with) so the
two conditions land in the same x-axis buckets. Prints a per-condition
`summarize_mc` table (grouped by `nominal_urgency_level`) and saves a combined
dodged-violin comparison plot to
`data/Hospital_open_loop/mc/<timestamp>_comparison/mc_comparison.pdf`.

`kwargs...` are forwarded to both `run_mc` calls (e.g. `v_max`,
`goop_version`, `linear_solver`, `planning_horizon`).
"""
function compare_priority_mc(;
	num_trials = 50,
	rng_seed = 1,
	safety_clearance = 0.4,
	urgency_clearance = 0.8,
	noise_std = 0.2,
	total_time = 8.0,
	kwargs...,
)
	scenario = HospitalMPC.default_scenario()
	uniform_levels = zeros(Int, scenario.num_players)

	println("=== MC sweep 1/2: WITH priority (urgency_levels = $(scenario.urgency_levels)) ===")
	with_priority = run_mc(;
		num_trials, rng_seed, safety_clearance, urgency_clearance, noise_std, total_time,
		kwargs...,
	)

	println("\n=== MC sweep 2/2: NO priority (urgency_levels = $(uniform_levels)) ===")
	no_priority = run_mc(;
		num_trials, rng_seed, safety_clearance, urgency_clearance, noise_std, total_time,
		urgency_levels = uniform_levels, kwargs...,
	)

	println("\n--- WITH priority (grouped by real urgency tier) ---")
	summarize_mc(with_priority.rows; safety_clearance, group_by = :nominal_urgency_level)
	println("\n--- NO priority (grouped by real urgency tier) ---")
	summarize_mc(no_priority.rows; safety_clearance, group_by = :nominal_urgency_level)

	combined = vcat(
		[merge(r, (; condition = :with_priority)) for r in with_priority.rows],
		[merge(r, (; condition = :no_priority)) for r in no_priority.rows],
	)

	fig = plot_mc_comparison(
		combined;
		safety_clearance,
		urgency_clearance,
		condition_order = [:with_priority, :no_priority],
		condition_labels = ["with priority", "no priority"],
	)

	comparison_dir = joinpath(
		"data", "Hospital_open_loop", "mc",
		Dates.format(Dates.now(), "yyyy-mm-ddTHH-MM-SS") * "_comparison",
	)
	mkpath(comparison_dir)
	Hospital.CairoMakie.save(joinpath(comparison_dir, "mc_comparison.pdf"), fig)
	JLD2.save_object(joinpath(comparison_dir, "mc_comparison_rows.jld2"), Dict("rows" => combined))
	println("\nSaved comparison plot to $(joinpath(comparison_dir, "mc_comparison.pdf"))")

	(;
		rows_with_priority = with_priority.rows,
		rows_no_priority = no_priority.rows,
		run_dir_with_priority = with_priority.run_dir,
		run_dir_no_priority = no_priority.run_dir,
		comparison_dir,
	)
end

end
