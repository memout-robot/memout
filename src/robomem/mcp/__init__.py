"""MCP tool layer: what an agent may look at and what it may command.

Backend-agnostic on purpose. The same tool surface serves the simulator and the
real robot, which is the offline/online symmetry docs/DESIGN.md section 2 asks
for. Putting this layer inside the real-robot controller would have locked the
simulator out of it, and most experiments run in simulation.

Division of knowledge:

    backend      hardware and simulator truths -- frames already RGB, depth
                 already in metres, timestamps, camera geometry
    tools        agent-facing policy -- schemas, image budget, safety clamps
"""
