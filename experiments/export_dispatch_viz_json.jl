#=
	Builds/exports the flat JSON shape the "Priority Corridor Dispatch"
	visualization expects (positions, urgency levels, goal/initial states,
	per-step solver status) from a closed-loop MPC trajectory.

	`dispatch_viz_json(...)` is the pure, dependency-free builder — `HospitalMPC.
	run_mpc` calls it directly on in-memory data so every run writes its own
	trajectory_data.json alongside mpc_solution.jld2 without a JLD2 round-trip.

	`export_dispatch_viz_json(run_dir; ...)` re-derives it from an already-saved
	mpc_solution.jld2, for runs that predate this being automatic:

		julia --project=experiments experiments/export_dispatch_viz_json.jl <run_dir> [output_path]

	The resulting file can be pasted into the visualization's embedded
	<script id="trajectory-data"> tag, or loaded live via its "Load Data" button.
=#

using JLD2

function dispatch_viz_json(;
	dt,
	safety_clearance,
	urgency_clearance,
	urgency_levels,
	initial_states,
	goal_positions,
	statuses,
	positions, # positions[i][t] = [x, y] for player i at step t
)
	n = length(positions)
	T = length(positions[1])

	io = IOBuffer()
	print(io, "{")
	print(io, "\"dt\":", dt, ",")
	print(io, "\"numAgents\":", n, ",")
	print(io, "\"numSteps\":", T, ",")
	print(io, "\"safetyClearance\":", safety_clearance, ",")
	print(io, "\"urgencyClearance\":", urgency_clearance, ",")

	print(io, "\"urgencyLevels\":[", join(urgency_levels, ","), "],")

	print(io, "\"initialStates\":[")
	for i in 1:n
		print(io, "[", initial_states[i][1], ",", initial_states[i][2], "]")
		i < n && print(io, ",")
	end
	print(io, "],")

	print(io, "\"goalPositions\":[")
	for i in 1:n
		print(io, "[", goal_positions[i][1], ",", goal_positions[i][2], "]")
		i < n && print(io, ",")
	end
	print(io, "],")

	print(io, "\"statuses\":[")
	for t in 1:length(statuses)
		print(io, "\"", statuses[t], "\"")
		t < length(statuses) && print(io, ",")
	end
	print(io, "],")

	print(io, "\"positions\":[")
	for i in 1:n
		print(io, "[")
		for t in 1:T
			print(io, "[", round(positions[i][t][1]; digits = 4), ",", round(positions[i][t][2]; digits = 4), "]")
			t < T && print(io, ",")
		end
		print(io, "]")
		i < n && print(io, ",")
	end
	print(io, "]}")

	String(take!(io))
end

function export_dispatch_viz_json(run_dir; output_path = joinpath(run_dir, "trajectory_data.json"), safety_clearance = 0.5, urgency_clearance = 0.8)
	d = JLD2.load_object(joinpath(run_dir, "mpc_solution.jld2"))
	json = dispatch_viz_json(;
		dt = d["Δt"],
		safety_clearance,
		urgency_clearance,
		urgency_levels = d["urgency_levels"],
		initial_states = d["initial_states"],
		goal_positions = d["goal_positions"],
		statuses = d["step_statuses"],
		positions = d["closed_loop_positions"],
	)
	open(output_path, "w") do f
		write(f, json)
	end
	output_path
end

if abspath(PROGRAM_FILE) == @__FILE__
	length(ARGS) >= 1 || error("Usage: julia export_dispatch_viz_json.jl <run_dir> [output_path]")
	run_dir = ARGS[1]
	output_path = length(ARGS) >= 2 ? ARGS[2] : joinpath(run_dir, "trajectory_data.json")
	path = export_dispatch_viz_json(run_dir; output_path)
	println("Exported to $(path)")
end
