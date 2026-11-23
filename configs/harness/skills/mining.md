# Mining

## Choose a working height

Use Thinking's assigned height when given. For ordinary underground iron mining, start with feet Y=16. High mountains can also have abundant iron. For diamonds, start with feet Y=-59 for branch mining near the bottom of the Overworld. Use an iron or better pickaxe for diamonds and check for lava before cutting into a new face.

## Open a route

Read the assigned height, heading, and goal. Use `dig_staircase` to cut one descending section and `dig_tunnel` to cut one level section. A level section is one block wide, two blocks high, and up to four blocks long. Choose the direction and section length yourself, respecting any constraints from Thinking. Start from a supported landing. Use the observed feet Y to shorten the final descending section when the goal specifies an exact height.

Read the returned position and completed steps before moving on. From the new working face, check both `iron_ore` and `deepslate_iron_ore` for iron, or `diamond_ore` and `deepslate_diamond_ore` for diamonds. When the assignment specifies a search radius, use it. An empty result for one type leaves the other unknown. Use `dig_block` on an observed ore block and verify the pickup. For a nearby target behind a small obstruction, set `clear_path: true` to remove up to two safe blocks from your current stand. For a distant target or a different height, cut a short section toward it before trying to mine it. Ore coordinates from a search are block targets, not walkable feet positions. After a partial cut, survey the last confirmed face. Choose the next cut based on what you found and how much of the task remains.

## Cross a cave opening

Stay on the last supported step when a cut opens onto a cave or drop. Read the receipt, nearby blocks, and hostile observations. Use `inspect_block` to locate a solid lip, the next floor, and exposed sides.

Build one cell at a time from cover. Use blocks you hold, preferring dirt and then cobblestone or stone. With `place_block`, choose an observed solid `reference_position` and a face pointing into the intended empty cell. Support the floor and close exposed sides at foot and head height. Cover overhead or opposite gaps that expose the corridor. Verify the placement and floor before moving, keeping a two-block-high lane and a route back. Continue toward the opposite solid face when the crossing is protected.

When support or materials run out, or liquids or threats make the crossing unsafe, stay behind cover. For a flexible route, branch from the last safe step. For a fixed heading or a blocked assignment, report the observed blocker and position to Thinking.

## Continue or hand off

Check your observed position, confirmed pickups, and the tool's stopping reason before choosing another action. After a failed dig, placement, or craft, check the blocker, available equipment, and access to supplies before retrying. When returning to Thinking, report confirmed progress and findings in the handoff note.
