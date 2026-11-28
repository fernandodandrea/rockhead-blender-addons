# Rockhead Blender Add-ons

Independent Blender add-ons for snapping, rigging, mesh editing, and mesh selection.

| Add-on | Source | Version | Minimum Blender declared by the add-on |
| --- | --- | --- | --- |
| Rockhead Snap Ops | [`RockheadSnapOps.py`](RockheadSnapOps.py) | 1.5.0 | 4.0 |
| Rockhead Bone Clipboard | [`RockheadCopyBones.py`](RockheadCopyBones.py) | 0.4.6 | 4.5 |
| Rockhead Mesh Tools | [`rockhead_mesh_tools.py`](rockhead_mesh_tools.py) | 0.1.21 | 5.0 |
| Rockhead Surface Stats | [`rockhead_surface_stats.py`](rockhead_surface_stats.py) | 0.2.0 | 4.5 |

## Installation

1. Download the Python file for each add-on you want to use.
2. In Blender, open **Edit → Preferences → Add-ons**. Choose **Install from Disk** from the top-right menu, or use **Install…** in Blender 4.0 and 4.1. Select the Python file.
3. Enable the add-on in the list if needed. Snap Ops appears as **Rockhead Games snap menu extension**, and Bone Clipboard appears as **Rockhead Bone Clipboard (4.5+)**.

To display the custom Rockhead icon, place [`rockhead_icons/rockhead_head_64.png`](rockhead_icons/rockhead_head_64.png) alongside the installed scripts with the indicated folder structure, then reload the add-ons. The scripts also support installation without the icon.

## Rockhead Snap Ops

Open **Snap** in the 3D Viewport (`Shift+S` with the default keymap).

| Command | How to use it |
| --- | --- |
| **Cursor to Circumcenter** | Select exactly three or four objects, vertices in Mesh Edit Mode, or bones in Pose Mode. The cursor moves to the center of the circle through three points or the sphere through four. For coplanar points, the four-point calculation falls back to the first three. For three collinear points, it uses their average. |
| **Look at Cursor** | In Object Mode, rotate the selected objects so their chosen axis points toward the cursor. Use **Axis** and **Reverse** in **Adjust Last Operation**. The default is Z. Armature Edit Mode also has a bone alignment command. |
| **Round Vertices** | In Mesh Edit Mode, round the selected vertices' local coordinates to a grid. Set a positive increment on each axis in **Adjust Last Operation**. The defaults are 0.5 on X, Y, and Z. |
| **Distance global** and **Distance local** | Select one object, vertex, or pose bone to measure to the cursor, or select two to measure between them. The menu shows the values. Click an entry to copy its value to the system clipboard. The local measurement requires two selected elements. |
| **Copy Vertex Location** and **Paste Vertex Location** | Select one vertex in the active mesh in Edit Mode for each operation. Copy stores the world position in the add-on's internal buffer. Paste writes the saved components into the destination vertex's local coordinates and can flip their signs with **Mirror X**, **Mirror Y**, and **Mirror Z**. A transformed destination object can place the vertex at a different world position. |

In Object Mode, choose **Select → Select Children of Selected** to select the direct children of the selected objects. In **Adjust Last Operation**, enable **Extended** to retain the original selection or **All Children** to include descendants at every level.

In Pose Mode, select a bone with an IK constraint and a pole target. Open **Bone Constraints** in the Properties editor and use **Adjust Pole Angle** under that constraint to calculate its pole angle from the IK chain and pole target.

### Current limitations

- **Cursor to Circumcenter** reads object `Location` values. Parented objects can produce a result in the wrong coordinate space. The Armature Edit Mode command can appear enabled but fails when it reads `EditBone.head_local`.
- **Look at Cursor** is unavailable in Mesh Edit Mode. The Pose Mode command fails in Blender 5.1 because it reads a bone selection property that is unavailable there.
- For pose bones, the distance labeled **global** uses the pose-bone matrices and omits the armature object's world matrix.

## Rockhead Bone Clipboard

1. In the source armature's Edit Mode, select the bones and right-click. Under **Rockhead Bone Clipboard**, choose **Copy Bones**.
2. Enter Edit Mode on the destination armature, in the same file or another blend file. Right-click and choose **Paste Bones**.
3. Review the clipboard and missing-reference counts in the paste dialog. Use **Keep Source** to try to reuse the source armature by name for missing internal constraint targets, or **Leave Empty** to clear the missing bone reference.

Copy places JSON on the system clipboard. Paste creates new bones in the destination armature's local space and generates unique names for duplicates. It tries to restore parenting, bone collections, custom properties, and pose constraints. Internal references can follow the renamed bones, and external constraint targets are looked up by object name in the destination file.

## Rockhead Mesh Tools

In Mesh Edit Mode, select geometry on the active mesh and open **Mesh → Rockhead**.

| Command | Input and behavior |
| --- | --- |
| **Tessellate by Eccentricity** | Select faces with an even number of sides and at least four edges. The operator finds the pair of opposite edges whose midpoints are closest, then subdivides the edges and attempts to connect those midpoints. Enable **Only Quads** to limit the operation to four-sided faces. |
| **Tessellate by Random Vertex Dupe** | Select vertices with eligible internal edges. The operator chooses two edges that share the vertex and a face, and attempts to subdivide and connect their midpoints. **Use Seed** enables a fixed random seed, and **Merge Midpoints** is enabled by default. |
| **Planarize Faces (Multipass)** | Select faces to repeatedly project their vertices onto each face's plane. Use **Iterations** to set the number of passes. |
| **Relax (Preserve Volume-ish)** | Select vertices to smooth them by moving each one toward the average of its edge neighbors. **Preserve Normal Component** removes displacement along the original vertex normals and is enabled by default. |

The tessellation commands run mesh cleanup that can remove wire edges from the active mesh.

## Rockhead Surface Stats

In Mesh Edit Mode, open the 3D Viewport sidebar (`N`) and go to **Rockhead → Rockhead Surface Stats**. The **Sidebar Tab** setting in the add-on preferences changes the tab name.

Select faces or edges on the active mesh and click **Refresh**. The panel shows the count, total, minimum, maximum, mean, median, and midpoint between minimum and maximum for face areas and edge lengths. Measurements use mesh-local coordinates. **Refresh** also sets the filter range to the current selection's minimum and maximum when a selection exists.

- Set **Min** and **Max**, then use **Filter selection** to retain selected elements within the inclusive range.
- Use **Add from mesh** to select every element in the active mesh within that range while keeping the existing selection.
- Use **Small**, **Middle**, or **Large** to retain the corresponding quantile band of the current selection by area or length. The available bands are 50%, 33.3%, 25%, and 10%. Elements equal to either cutoff are included.

## License

[MIT](LICENSE)
