import bpy
import bmesh
import mathutils
import os
import bpy.utils.previews
from mathutils import Vector, Matrix
import numpy as np
from mathutils.geometry import intersect_sphere_sphere_2d as sss

bl_info = {
    "name": "Rockhead Games snap menu extension",
    "author": "Fernando D'Andrea",
    "version": (1, 5, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Edit Mode, Mesh > Snap",
    "description": "Add operations to relocate objects and sub-objects.",
    "category": "3D View"
}


_preview_collections = {}


def _register_icons():
    previews = bpy.utils.previews.new()
    icon_path = os.path.join(
        os.path.dirname(__file__),
        "rockhead_icons",
        "rockhead_head_64.png",
    )
    if os.path.exists(icon_path):
        previews.load("rockhead", icon_path, "IMAGE")
    _preview_collections["main"] = previews


def _unregister_icons():
    previews = _preview_collections.pop("main", None)
    if previews is not None:
        bpy.utils.previews.remove(previews)


def _rockhead_icon_id():
    previews = _preview_collections.get("main")
    icon = previews.get("rockhead") if previews is not None else None
    return icon.icon_id if icon is not None else 0


def _draw_rockhead_label(layout, text="Rockhead"):
    icon_id = _rockhead_icon_id()
    if icon_id:
        layout.label(text=text, icon_value=icon_id)
    else:
        layout.label(text=f"🗿 {text}")


def calculate_circumcenter_3d(p1, p2, p3, context=None):

    def barycentric_to_world(p1, p2, p3, u, v, w):

        return (u*p1 + v*p2 + w*p3) / (u + v + w)

    a = p3 - p2
    b = p1 - p3
    c = p2 - p1

    u = a.length_squared * b.dot(c)
    v = b.length_squared * c.dot(a)
    w = c.length_squared * b.dot(a)

    if (u + v + w) == 0:
        if context is not None:
            context.report({'WARNING'}, "The 3 points are colinear. Using average instead!")
        return (p1 + p2 + p3) / 3

    try:
        center = barycentric_to_world(p1, p2, p3, u, v, w)
    except ZeroDivisionError:
        return None
    except ValueError:
        return None

    return center


def calculate_circumcenter_4d(A, B, C, D):
    """
    Calculates the circumcenter of a sphere that touches four points in 3D space.
    Args:
        A, B, C, D (mathutils.Vector): Points in 3D space.
    Returns:
        circumcenter (mathutils.Vector): The circumcenter of the sphere.
    """

    # Convert to numpy arrays
    A, B, C, D = np.array(A), np.array(B), np.array(C), np.array(D)

    # Create the system matrix, with rows corresponding to the equations (Ax + By + Cz - D = 0)
    M = np.array([
        [2*(B[0]-A[0]), 2*(B[1]-A[1]), 2*(B[2]-A[2])],
        [2*(C[0]-B[0]), 2*(C[1]-B[1]), 2*(C[2]-B[2])],
        [2*(D[0]-C[0]), 2*(D[1]-C[1]), 2*(D[2]-C[2])]
    ])

    # Create the right-hand side vector
    RHS = np.array([
        B[0]**2 + B[1]**2 + B[2]**2 - A[0]**2 - A[1]**2 - A[2]**2,
        C[0]**2 + C[1]**2 + C[2]**2 - B[0]**2 - B[1]**2 - B[2]**2,
        D[0]**2 + D[1]**2 + D[2]**2 - C[0]**2 - C[1]**2 - C[2]**2
    ])

    # Solve the system of equations
    try:
        center = np.linalg.solve(M, RHS)
    except np.linalg.LinAlgError:
        return None

    return Vector(center)


class ROCKHEAD_OT_MoveToCircumcenterOperator(bpy.types.Operator):
    bl_idname = "mesh.cursor_to_circumcenter_operator"
    bl_label = "Cursor to Circumcenter"
    bl_icon = "MESH_CIRCLE"
    bl_description = "Move the cursor to the circumcenter of the circle/sphere defined by the other 3/4 selected entities"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.object

        if obj is None:
            return False

        if obj.type == 'MESH':
            if obj.mode == 'EDIT':
                me = obj.data
                bm = bmesh.from_edit_mesh(me)
                selected_verts = [v for v in bm.verts if v.select]
                active_vert = bm.select_history.active

                # if len(selected_verts) != 5 or not isinstance(active_vert, bmesh.types.BMVert):
                if len(selected_verts) == 4 or len(selected_verts) == 3:
                    return True

        if obj.mode == 'OBJECT':
            if len(context.selected_objects) == 4 or len(context.selected_objects) == 3:
                return True

        # check if object is armature and mode is pose
        if obj.type == 'ARMATURE':
            if obj.mode == 'POSE':
                #check if 3 or 4 bones are selected
                if len(context.selected_pose_bones) == 4 or len(context.selected_pose_bones) == 3:
                    return True

            if obj.mode == 'EDIT':
                #check if 3 or 4 bones are selected
                if len(context.selected_bones) == 4 or len(context.selected_bones) == 3:
                    return True

        return False


    def execute(self, context):

        obj = context.object

        #check if object contains vertices
        p = [];

        if obj.type == 'MESH' and obj.mode == 'EDIT':
            obj = bpy.context.edit_object
            me = obj.data
            bm = bmesh.from_edit_mesh(me)

            p = [obj.matrix_world @ v.co for v in bm.verts if v.select]

        # if obj.mode is object mode, get selected objects positions
        if obj.mode == 'OBJECT':
            p = [obj.location for obj in context.selected_objects]

        # if obj is armature and mode is pose, get selected bones positions
        if obj.type == 'ARMATURE':
            if obj.mode == 'POSE':
                p = [obj.matrix_world @ bone.head for bone in context.selected_pose_bones]
            if obj.mode == 'EDIT':
                p = [obj.matrix_world @ bone.head_local for bone in context.selected_bones]

        if len(p) == 3:
            circumcenter = calculate_circumcenter_3d(p[0], p[1], p[2], self)

        if len(p) == 4:
            circumcenter = calculate_circumcenter_4d(p[0], p[1], p[2], p[3])
            if circumcenter is None:
                circumcenter = calculate_circumcenter_3d(p[0], p[1], p[2], self)
                if circumcenter is not None:
                    self.report({'WARNING'}, "The 4 points are coplanar. Using 3D circumcenter instead!")

        if circumcenter is None:
            self.report({'ERROR'}, "Could not calculate circumcenter. Are the points colinear?")
            return {'CANCELLED'}

        # Display the distance between the circumcenter and the input points:\
        message = ""
        d = None
        warn = False
        for i in range(len(p)):
            message += "Distance to point {}: {}\n".format(i, (p[i] - circumcenter).length)
            if d is None:
                d = (p[i] - circumcenter).length
                continue
            if d != (p[i] - circumcenter).length:
                warn = True
        if warn:
            message = "The points are not equidistant from the circumcenter.\n" + message
        self.report({'WARNING'} if warn else {'INFO'}, message)

        context.scene.cursor.location = circumcenter

        return {'FINISHED'}


class ROCKHEAD_OT_LookAtCursorOperator(bpy.types.Operator):
    bl_idname = "view3d.look_at_cursor_operator"
    bl_label = "Look at Cursor"
    bl_icon = "HIDE_OFF"
    bl_description = "Points the object to the 3D cursor"
    bl_options = {'REGISTER', 'UNDO'}

    label = "Look at Cursor"
    
    axis: bpy.props.EnumProperty(
        name="Axis",
        description="Axis that will point to cursor",
        items=[
            ('X', "X", "X Axis"),
            ('Y', "Y", "Y Axis"),
            ('Z', "Z", "Z Axis"),
        ],
        default='Z',
    )

    reverse: bpy.props.BoolProperty(
        name = "Reverse",
        description = "Reverse the direction of the axis",
        default = False
    )

    @staticmethod
    def checkmode(context, silent=False):

        # if not silent:
        #     print(f'RockheadSnapOps: context: {context.mode}')
        #     print(f'RockheadSnapOps: selected objects: {len(context.selected_objects)}')
        #     for o in context.selected_objects:
        #         print(f'RockheadSnapOps:    obj: {o.name}, type: {o.type}, mode: {o.mode}')

        if len(context.selected_objects) == 0:
            print(f'RockheadSnapOps: No objects selected.')
            return {'NONE'}

        if context.mode == 'OBJECT':
            print(f'RockheadSnapOps: Object mode.')
            #check for selected objs
            if len(context.selected_objects) == 0:
                print(f'RockheadSnapOps: No objects selected.')
            return {'OBJECT'}
        
        #check if ALL selected objects are in edit mode
        
        if context.mode == 'EDIT_ARMATURE':
            print(f'RockheadSnapOps: Armature Edit Mode.')
            # check if there are bones selected:
            if len(context.selected_bones) == 0:
                print(f'RockheadSnapOps: No bones selected.')
                return {'NONE'}
            return {'ARMATURE_EDIT'}
        
        if context.mode == 'EDIT':
            #check object modes
            modes = set()
            types = set()
            for obj in context.selected_objects:
                modes.add(obj.mode)
                types.add(obj.type)
            if len(modes) == 0:
                print("RockheadSnapOps: No modes found.")
                return {'NONE'}
            if len(modes) > 1:
                print(f'RockheadSnapOps: Multiple modes found: {modes}')
                return {'NONE'}
            if 'EDIT' in modes:
                print(f'RockheadSnapOps: Edit all objects.')
                if 'MESH' in types:
                    print(f'RockheadSnapOps: Mesh Edit objects.')
                    return {'MESH_EDIT'}
                if 'ARMATURE' in types:
                    print(f'RockheadSnapOps: Armature Edit objects.')
                    #check selected bone count:
                    if len(context.selected_bones) == 0:
                        print(f'RockheadSnapOps: No bones selected.')
                        return {'NONE'}
                    return {'ARMATURE_EDIT'}
                print('RockheadSnapOps: No valid types found: {types}')
                return {'NONE'}
            
        if context.mode == 'POSE':
            print(f'RockheadSnapOps: Pose mode.')
            types = set()
            modes = set()
            for obj in context.selected_objects:
                types.add(obj.type)
                modes.add(obj.mode)
                
            if len(types) == 0:
                print("RockheadSnapOps: No types found.")
                return {'NONE'}
            if len(types) > 1:
                print(f'RockheadSnapOps: Multiple types found: {types}')
                return {'NONE'}
            if 'POSE' in modes:
                print(f'RockheadSnapOps: Pose objects.')
            
                if 'ARMATURE' in types:
                    print(f'RockheadSnapOps: Armature Pose object.')
                    #check bones selected count:
                    if len(context.selected_pose_bones) == 0:
                        print(f'RockheadSnapOps: No bones selected.')
                        return {'NONE'}
                    return {'ARMATURE_POSE'}
                return {'NONE'}
            return {'NONE'}
        return {'NONE'}


    def draw(self, context):
        mode = self.checkmode(context, silent=True)
        if mode == {'MESH_EDIT'}:
            self.layout.label(text="Mesh Edit Mode")
        if mode == {'OBJECT'}:
            self.layout.label(text="Object Mode")
            self.layout.prop(self, 'axis')
            self.layout.prop(self, 'reverse')
        if mode == {'ARMATURE_EDIT'}:
            self.layout.label(text="Armature Edit Mode")
        if mode == {'ARMATURE_POSE'}:
            self.layout.label(text="Armature Pose Mode")


    @staticmethod
    def rotate_bone_y_to_direction(bone, target_direction, roll=0):
        # Create the rotation matrix
        rotation_matrix = target_direction.to_track_quat('Y', 'Z').to_matrix().to_4x4()

        # Set bone head to the origin
        bone.transform(rotation_matrix, roll=roll, scale=False, translate=False)


    @staticmethod
    def align_bone_y_to_direction(bone, target_direction):
        # Create the rotation matrix
        rotation_matrix = target_direction.to_track_quat('Y', 'Z').to_matrix().to_4x4()

        # Adjust the bone's head and tail position
        tail_local = bone.tail - bone.head
        bone.tail = bone.head + tail_local @ rotation_matrix
        # Preserve the roll of the bone
        bone.align_roll(target_direction.cross(bone.z_axis))


    @staticmethod
    def rotate_faces(bm, me, cursor_location):

        for face in bm.faces:
            if face.select:
                try:
                    # Calculate the direction from the face's center to the cursor
                    face_center = face.calc_center_median()
                    direction_to_cursor = (cursor_location - face_center).normalized()

                    # Calculate the rotation difference
                    rotation_diff = face.normal.rotation_difference(direction_to_cursor)

                    # Rotate each vertex of the face around the face's center
                    for vert in face.verts:
                        vert.co -= face_center  # Translate vertex to origin
                        vert.co.rotate(rotation_diff)  # Rotate vertex
                        vert.co += face_center  # Translate vertex back
                except:
                    return False
        # Update the mesh
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=False)
        return True


    @classmethod
    def poll(cls, context):
        mode = cls.checkmode(context, silent=False)
        if mode == {'NONE'}:
            cls.label = "Look at Cursor ×"
        elif mode == {'OBJECT'}:
            cls.label = "Look at Cursor (Object)"
        elif mode == {'MESH_EDIT'}:
            cls.label = "Look at Cursor (Mesh Edit)"
        elif mode == {'ARMATURE_EDIT'}:
            cls.label = "Look at Cursor (Armature Edit)"
        elif mode == {'ARMATURE_POSE'}:
            cls.label = "Look at Cursor (Armature Pose)"
        else:
            cls.label = "Look at Cursor"
        return (mode != {'NONE'})


    def execute(self, context):

        cursor_location = context.scene.cursor.location
        active_object = context.active_object
        mode = self.checkmode(context, silent=True)

        if mode == {'NONE'}:
            return {'CANCELLED'}

        if mode == {'OBJECT'}:
            for obj in context.selected_objects:
                direction = cursor_location - obj.location
                if self.reverse:
                    direction = obj.location - cursor_location
                direction.normalize()
                try:
                    if self.axis == 'X':
                        obj_rot = direction.to_track_quat('X', 'Z')
                    elif self.axis == 'Y':
                        obj_rot = direction.to_track_quat('Y', 'Z')
                    else:
                        obj_rot = direction.to_track_quat('Z', 'Y')
                except ValueError:
                    self.report({'ERROR'}, "Could not point object to cursor. Are the object and cursor in the same location?")
                    return {'CANCELLED'}

                obj.rotation_euler = obj_rot.to_euler()
            bpy.context.view_layer.update()
            return {'FINISHED'}

        if mode == {'MESH_EDIT'}:
            ok = False
            for obj in context.selected_objects:

                if obj is None:
                    continue
                
                if obj.type != 'MESH' or obj.mode != 'EDIT':
                    continue
                
                me = obj.data
                select_mode = bpy.context.tool_settings.mesh_select_mode
                vertex_select, edge_select, face_select = select_mode

                if face_select:
                    bm = bmesh.from_edit_mesh(me)
                    bm.faces.ensure_lookup_table()
                    if self.rotate_faces(bm, me, cursor_location):
                        ok = True
                else:
                    continue
            if ok:   
                bpy.context.view_layer.update()
                return {'FINISHED'}
            return {'CANCELLED'}
        
        if mode == {'ARMATURE_EDIT'}:
            ok = False
            for obj in context.selected_objects:
                # Ensure we are in edit mode for the armature
                if obj.mode != 'EDIT' or bpy.context.object.type != 'ARMATURE':
                    continue

                armature = bpy.context.object.data
                # Go through all bones in edit mode
                for bone in armature.edit_bones:
                    if bone.select:
                        print(f'RockheadSnapOps: {bone.name}')
                        # Direction from bone head to cursor
                        direction_to_cursor = (cursor_location - bone.head).normalized()
                        # Align bone's y-axis to this direction
                        self.align_bone_y_to_direction(bone, direction_to_cursor)
                        # self.rotate_bone_y_to_direction(bone, direction_to_cursor, roll=bone.roll)
                        ok = True

                # Update the armature
                bpy.ops.object.mode_set(mode='OBJECT')
                bpy.ops.object.mode_set(mode='EDIT')
            
            
            if ok:
                bpy.context.view_layer.update()
                return {'FINISHED'}
            return {'CANCELLED'}
        
        if mode == {'ARMATURE_POSE'}:
            ok = False
            print("RockheadSnapOps: >>> ARMATURE_POSE")
            for obj in context.selected_objects:
                # Ensure we are in pose mode for the armature
                print(f'RockheadSnapOps: >>>    obj: {obj.name}, type: {obj.type}, mode: {obj.mode}')
                if obj.mode != 'POSE' or obj.type != 'ARMATURE':
                    return {'CANCELLED'}

                selected_pose_bones = [bone for bone in obj.pose.bones if bone.bone.select]

                for pose_bone in selected_pose_bones:
                          
                    cursor_location_world = bpy.context.scene.cursor.location
                    bone_head_world = obj.matrix_world @ pose_bone.matrix.translation
                    direction_world = (bone_head_world - cursor_location_world).normalized()

                    bone_forward_local = Vector((0, 1, 0))  # Assume Y-axis forward
                    bone_forward_world = (obj.matrix_world @ pose_bone.matrix) @ bone_forward_local


                    rotation_to_target = bone_forward_world.rotation_difference(direction_world)

                    # make rotation local
                    # rotation_to_target = pose_bone.bone.matrix_local.inverted() @ rotation_to_target @ pose_bone.bone.matrix_local
                    rotation_to_target_local = pose_bone.matrix.inverted().to_quaternion() @ rotation_to_target

                    # Apply the rotation in local space to the bone
                    # rotation_quaternion = rotation_to_target @ pose_bone.rotation_quaternion

                    if pose_bone.rotation_mode == 'QUATERNION':
                        pose_bone.rotation_quaternion = rotation_to_target_local
                    elif pose_bone.rotation_mode == 'AXIS_ANGLE':
                        pose_bone.rotation_axis_angle = rotation_to_target_local.to_axis_angle()
                    elif pose_bone.rotation_mode == 'XYZ':
                        pose_bone.rotation_euler = rotation_to_target_local.to_euler()

                    # Update the scene
                    bpy.context.view_layer.update()
                    ok = True


                # Update the armature
            if ok:
                bpy.context.view_layer.update()
                return {'FINISHED'}
            return {'CANCELLED'}

        return {'CANCELLED'}


class ROCKHEAD_OT_RoundVerticesOperator(bpy.types.Operator):
    """Round selected vertices of selected objects to the nearest rounded coordinates"""
    bl_idname = "object.round_vertices"
    bl_label = "Round Vertices"
    bl_options = {'REGISTER', 'UNDO'}
    bl_icon = "ALIGN_FLUSH"
    bl_description = "Round selected vertices of selected objects to the nearest rounded coordinates"

    # Operator properties for rounding values
    rounding_x: bpy.props.FloatProperty(name="Rounding X", default=0.5, min=0.0)
    rounding_y: bpy.props.FloatProperty(name="Rounding Y", default=0.5, min=0.0)
    rounding_z: bpy.props.FloatProperty(name="Rounding Z", default=0.5, min=0.0)
    use_world_coordinates: bpy.props.BoolProperty(name="Use World Coordinates", default=False)

    def execute(self, context):
       # Rounding values
        rounding = [self.rounding_x, self.rounding_y, self.rounding_z]

        # Function to round the position
        def round_position(pos, round_vals):
            return [round(p / rv) * rv for p, rv in zip(pos, round_vals)]

        # Iterate through all selected objects
        for obj in bpy.context.selected_objects:
            # Check if the object is a mesh
            if obj.type == 'MESH':
                
                if obj.mode == 'EDIT':
                    
                    mode_set = bpy.ops.object.mode_set
                    
                    # Ensure we're using the object's local coordinates
                    bpy.context.view_layer.objects.active = obj
                    # bpy.ops.object.mode_set(mode='EDIT')
                    bpy.ops.mesh.select_mode(type='VERT')

                    # Create a bmesh to access mesh data
                    bm = bmesh.from_edit_mesh(obj.data)

                    # World matrix for coordinate transformation
                    world_matrix = obj.matrix_world if self.use_world_coordinates else mathutils.Matrix()

                    # Iterate through all selected vertices
                    for v in bm.verts:
                        if v.select:
                            # Apply transformation for world coordinates if needed
                            # transformed_co = world_matrix @ v.co if self.use_world_coordinates else v.co
                            transformed_co = v.co
                            # Round the vertex position
                            rounded_co = round_position(transformed_co, rounding)
                            # Convert rounded_co to a Vector
                            rounded_co_vector = mathutils.Vector(rounded_co)
                            # Reverse the transformation for world coordinates if applied
                            v.co = world_matrix.inverted() @ rounded_co_vector if self.use_world_coordinates else rounded_co_vector
                            # Update the mesh from bmesh
                            bmesh.update_edit_mesh(obj.data)


        # Update the scene
        bpy.context.view_layer.update()

        return {'FINISHED'}
    
    def draw(self, context):
            self.layout.prop(self, 'rounding_x')
            self.layout.prop(self, 'rounding_y')
            self.layout.prop(self, 'rounding_z')
            # self.layout.prop(self, 'use_world_coordinates')


    @classmethod
    def poll(cls, context):
        obj = context.object

        if obj is None:
            return False

        if obj.type != 'MESH':
            return False
            
        if obj.mode != 'EDIT':
            return False
        return True


class ROCKHEAD_OT_AdjustPole(bpy.types.Operator):
    """Adjusts the IK pole angle to align with the current setup."""
    bl_idname = "constraint.dandrea_adjust_pole"
    bl_label = "Adjust IK Pole Angle"
    bl_description = "Adjust the IK pole angle based on selected bones and pole target."
    bl_options = {'REGISTER', 'UNDO'}
    constraint: bpy.props.StringProperty(name="Constraint Name")
    

    @classmethod
    def poll(cls, context):
        return context.active_pose_bone is not None


    def execute(self, context):

        self.report({'INFO'}, "Adjusting IK pole angle...")
        
        def signed_angle(vector_u, vector_v, normal):
            # Normal specifies orientation
            angle = vector_u.angle(vector_v)
            if vector_u.cross(vector_v).angle(normal) < 1:
                angle = -angle
            return angle

        def get_pole_angle(base_bone, ik_bone, pole_location):
            pole_normal = (ik_bone.tail - base_bone.head).cross(pole_location - base_bone.head)
            projected_pole_axis = pole_normal.cross(base_bone.tail - base_bone.head)
            return signed_angle(base_bone.x_axis, projected_pole_axis, base_bone.tail - base_bone.head)


        bone = context.active_pose_bone
        if not bone:
            self.report({'ERROR'}, "No active bone selected!")
            return {'CANCELLED'}

        # Access the constraint using the string name stored in self.constraint
        cons = bone.constraints.get(self.constraint)
        
        if not cons or cons.type != 'IK':
            self.report({'ERROR'}, "No valid IK constraint found or wrong constraint type!")
            return {'CANCELLED'}

        context_mode = context.mode
        bpy.ops.object.mode_set(mode='POSE')
        ik_bone = context.pose_bone
        
        self.report({'INFO'}, f"ik_bone: {ik_bone}")

        cons = ik_bone.constraints[self.constraint]
        
        self.report({'INFO'}, f"Constraint: {cons}")
        
        if cons is None:
            return {'CANCELLED'}
        
        cons_mute = cons.mute
        base_bone = ik_bone
        
        if cons.chain_count > 0:
            for i in range(1, cons.chain_count):
                base_bone = base_bone.parent
        else:
            if base_bone is not None:
                while base_bone.parent is not None:
                    base_bone = base_bone.parent
        
        self.report({'INFO'}, f"Base bone: {base_bone}")
                
        if base_bone is None:
            return {'CANCELLED'}
        
        pole_bone = cons.pole_target
        self.report({'INFO'}, f"Pole bone: {pole_bone}")
        
        if pole_bone is None:
            return {'CANCELLED'}
        
        pole_angle_in_radians = 0.0;
        
        if pole_bone.type == 'ARMATURE':
            if cons.pole_subtarget:
                if context.object.pose.bones[cons.pole_subtarget] is not None:
                    pole_bone = context.object.pose.bones[cons.pole_subtarget]
                    pole_angle_in_radians = get_pole_angle(base_bone, ik_bone, pole_bone.matrix.translation)
        
        self.report({'OPERATOR'}, f"Pole node: {pole_bone}")
        self.report({'INFO'}, f"Angle in radians: {pole_angle_in_radians}")
        
        if pole_bone is None:
            return {'CANCELLED'}
        
        if (base_bone is not None) and (pole_bone is not None):
            cons_mute = cons.mute
            cons.mute = True
            bpy.ops.object.mode_set(mode='EDIT')
            pole_angle_in_radians = get_pole_angle(base_bone, ik_bone, pole_bone.matrix.translation)
            pole_angle_in_deg = round(180*pole_angle_in_radians/3.141592653589793, 3)
            self.report({'INFO'}, f"Pole angle in degrees: {pole_angle_in_deg}")

            cons.mute = cons_mute
            cons.pole_angle = pole_angle_in_radians
            bpy.ops.object.mode_set(mode=context_mode)

        return {'FINISHED'}


class ROCKHEAD_OT_select_children(bpy.types.Operator):
    """Select Immediate Children of Selected Objects"""
    bl_idname = "rockhead.select_children"
    bl_label = "Select Children of Selected"
    bl_options = {'REGISTER', 'UNDO'}
    
    extended: bpy.props.BoolProperty(
        name="Extended",
        description="Keep original objects selected",
        default=False
    )
    
    allchildren: bpy.props.BoolProperty(
        name="All Children",
        description="Select all children (not just immediate children)",
        default=False
    )

    def execute(self, context):
        selected_objects = context.selected_objects
        new_selection = set()

        for obj in selected_objects:
            children = obj.children_recursive if self.allchildren else obj.children
            new_selection.update(children)

        if not self.extended:
            bpy.ops.object.select_all(action='DESELECT')
        
        for obj in new_selection:
            obj.select_set(True)

        return {'FINISHED'}


class ROCKHEAD_OT_MeasureDistance(bpy.types.Operator):
    """Measure the distance between two selected objects"""
    bl_idname = "rockhead.measuredistance"
    bl_label = "Measures the distance between two objects to the clipboard"
    # bl_icon = "FIXED_SIZE"
    bl_options = {'REGISTER', 'UNDO'}
    
    # declare class vars:
    measure = -1.0
    measurelocal = -1.0

    use_local: bpy.props.BoolProperty(
        name="Local",
        description="Copy the local-space distance instead of the global distance",
        default=False,
        options={'SKIP_SAVE'},
    )
    
    @classmethod
    def return_distance(cls, context, obj1, obj2):
        #get the distance between two objects:
        if obj1 is None or obj2 is None:
            return -1.0
        
        if obj1 == obj2:
            return 0.0
        
        distance = (obj1 - obj2).length

        return distance
        
    @classmethod
    def poll(cls, context):
        
        loc0 = None
        loc1 = None
        
        if context.mode == 'OBJECT':
                            
            
            if len(context.selected_objects) == 1:
                # get cursor location
                loc0 = context.selected_objects[0].matrix_world.translation
                loc1 = context.scene.cursor.location
                cls.measure = cls.return_distance(context, loc0, loc1)
                cls.measurelocal = -1.0
                return True
                
            if len(context.selected_objects) == 2:
                
                loc0 = context.selected_objects[0].location
                loc1 = context.selected_objects[1].location
                cls.measurelocal = cls.return_distance(context, loc0, loc1)
                loc0 = context.selected_objects[0].matrix_world.translation
                loc1 = context.selected_objects[1].matrix_world.translation
                cls.measure = cls.return_distance(context, loc0, loc1)
                return True

            cls.measurelocal = -1.0
            cls.measure = -1.0
            return False
            
        
        if context.mode == 'EDIT_MESH':
            
            # Get the active object (it should be a mesh)
            obj = bpy.context.active_object
            # Create a BMesh representation to access the mesh data in Edit Mode
            bm = bmesh.from_edit_mesh(obj.data)
            selected_verts = [v for v in bm.verts if v.select]
            
            if len(selected_verts) == 1:
                loc0 = context.active_object.matrix_world @ selected_verts[0].co
                loc1 = context.scene.cursor.location
                cls.measure = cls.return_distance(context, loc0, loc1)
                cls.measurelocal = -1.0
                return True
            
            if len(selected_verts) == 2:
                loc0 = selected_verts[0].co
                loc1 = selected_verts[1].co
                cls.measurelocal = cls.return_distance(context, loc0, loc1)
                loc0 = context.active_object.matrix_world @ selected_verts[0].co
                loc1 = context.active_object.matrix_world @ selected_verts[1].co
                cls.measure = cls.return_distance(context, loc0, loc1)
                return True
            
            cls.measure = -1.0
            return False
        
        if context.mode == 'POSE':
            
            if len(context.selected_pose_bones) == 1:

                loc0 = context.selected_pose_bones[0].matrix @ context.selected_pose_bones[0].head
                loc1 = context.scene.cursor.location
                cls.measure = cls.return_distance(context, loc0, loc1)
                cls.measurelocal = -1.0
                return True
            
            if len(context.selected_pose_bones) == 2:

                loc0 = context.selected_pose_bones[0].head
                loc1 = context.selected_pose_bones[1].head
                cls.measurelocal = cls.return_distance(context, loc0, loc1)
                loc0 = context.selected_pose_bones[0].matrix @ context.selected_pose_bones[0].head
                loc1 = context.selected_pose_bones[1].matrix @ context.selected_pose_bones[1].head
                cls.measure = cls.return_distance(context, loc0, loc1)
                return True
            
            cls.measurelocal = -1.0
            cls.measure = -1.0
            return False
        
        cls.measurelocal = -1.0
        cls.measure = -1.0
        return False
    
    def execute(self, context):
        value = self.measurelocal if self.use_local else self.measure
        if value < 0:
            self.report({'WARNING'}, "The requested distance is not available")
            return {'CANCELLED'}

        context.window_manager.clipboard = str(value)
        self.report({'INFO'}, "Distance copied to clipboard: " + str(value))
        return {'FINISHED'}


rockhead_ot_copypastelocation_position = mathutils.Vector((0, 0, 0))


class ROCKHEAD_OT_CopyVertexLocation(bpy.types.Operator):
    """Copies vertex position"""
    bl_idname = "rockhead.copyvertexlocation"
    bl_label = "Copy Vertex position"
    bl_options = {'REGISTER', 'UNDO'}

    buffer_position = mathutils.Vector((0, 0, 0))

    @classmethod
    def poll(cls, context):
        # check if mesh, edit mode, 1 vertex selected:
        if context.mode == 'EDIT_MESH':
            obj = bpy.context.active_object
            bm = bmesh.from_edit_mesh(obj.data)
            selected_verts = [v for v in bm.verts if v.select]
            if len(selected_verts) == 1:
                return True
        return False

 
    def execute(self, context):
        #copies vertex position 
        if context.mode == 'EDIT_MESH':
            obj = context.active_object
            bm = bmesh.from_edit_mesh(obj.data)
            selected_verts = [v for v in bm.verts if v.select]
            if len(selected_verts) == 1:
                ROCKHEAD_OT_CopyVertexLocation.buffer_position = context.active_object.matrix_world @ selected_verts[0].co
                print(f'RockheadSnapOps: Copied position: {ROCKHEAD_OT_CopyVertexLocation.buffer_position}')
                return {'FINISHED'}
        return {'CANCELLED'}


class ROCKHEAD_OT_PasteVertexLocation(bpy.types.Operator):
    """Pastes vertex position"""
    bl_idname = "rockhead.pastevertexlocation"
    bl_label = "Paste Veetex position"
    bl_options = {'REGISTER', 'UNDO'}

    mirror_x: bpy.props.BoolProperty(name="Mirror X", default=False)
    mirror_y: bpy.props.BoolProperty(name="Mirror Y", default=False)
    mirror_z: bpy.props.BoolProperty(name="Mirror Z", default=False)


    @classmethod
    def poll(cls, context):
        # check if mesh, edit mode, 1 vertex selected:
        if context.mode == 'EDIT_MESH':
            obj = bpy.context.active_object
            bm = bmesh.from_edit_mesh(obj.data)
            selected_verts = [v for v in bm.verts if v.select]
            if len(selected_verts) == 1:
                return True
        return False

 
    def execute(self, context):
        #pastes vertex position 
        obj = context.active_object
        bm = bmesh.from_edit_mesh(obj.data)
        selected_verts = [v for v in bm.verts if v.select]
        if len(selected_verts) == 1:
            v = selected_verts[0]
            p = ROCKHEAD_OT_CopyVertexLocation.buffer_position
            p = mathutils.Vector((
                p[0] if not self.mirror_x else -p[0],
                p[1] if not self.mirror_y else -p[1],
                p[2] if not self.mirror_z else -p[2],
                ))
            print(f'RockheadSnapOps: Pasted position: {p}')
            v.co = p
            # refresh the mesh
            bmesh.update_edit_mesh(obj.data)

        return {'FINISHED'}


def draw_ik_adjustpole_button(self, context):
    layout = self.layout
    bone = context.active_pose_bone
    if bone:
        for constraint in bone.constraints:
            if constraint.type == 'IK':
                box = layout.box()
                icon_id = _rockhead_icon_id()
                if icon_id:
                    box.label(
                        text="IK Constraint: " + constraint.name,
                        icon_value=icon_id,
                    )
                else:
                    box.label(text="🗿 IK Constraint: " + constraint.name)
                row = box.row()
                op = row.operator(ROCKHEAD_OT_AdjustPole.bl_idname, icon='OUTLINER_OB_ARMATURE', text="Adjust Pole Angle")
                op.constraint = constraint.name  # Pass the constraint name to the operator


def snap_menu_draw(self, context):
    layout = self.layout
    is_pie = getattr(self, "bl_idname", "") == "VIEW3D_MT_snap_pie"
    if not is_pie:
        layout.separator()
        _draw_rockhead_label(layout)

    ROCKHEAD_OT_LookAtCursorOperator.poll(context)
    layout.operator(ROCKHEAD_OT_LookAtCursorOperator.bl_idname, text=ROCKHEAD_OT_LookAtCursorOperator.label, icon=ROCKHEAD_OT_LookAtCursorOperator.bl_icon)
    layout.operator(ROCKHEAD_OT_MoveToCircumcenterOperator.bl_idname, icon=ROCKHEAD_OT_MoveToCircumcenterOperator.bl_icon)
    layout.operator(ROCKHEAD_OT_RoundVerticesOperator.bl_idname, icon=ROCKHEAD_OT_RoundVerticesOperator.bl_icon)

    ROCKHEAD_OT_MeasureDistance.poll(context)
    global_distance = (
        str(ROCKHEAD_OT_MeasureDistance.measure)
        if ROCKHEAD_OT_MeasureDistance.measure >= 0
        else "--"
    )
    local_distance = (
        str(ROCKHEAD_OT_MeasureDistance.measurelocal)
        if ROCKHEAD_OT_MeasureDistance.measurelocal >= 0
        else "--"
    )
    icon_id = _rockhead_icon_id()
    if is_pie and icon_id:
        op = layout.operator(
            ROCKHEAD_OT_MeasureDistance.bl_idname,
            text=f"Distance global: {global_distance}",
            icon_value=icon_id,
        )
        op.use_local = False
        op = layout.operator(
            ROCKHEAD_OT_MeasureDistance.bl_idname,
            text=f"Distance local: {local_distance}",
            icon_value=icon_id,
        )
        op.use_local = True
    else:
        op = layout.operator(
            ROCKHEAD_OT_MeasureDistance.bl_idname,
            text=f"Distance global: {global_distance}",
        )
        op.use_local = False
        op = layout.operator(
            ROCKHEAD_OT_MeasureDistance.bl_idname,
            text=f"Distance local: {local_distance}",
        )
        op.use_local = True

    layout.operator(
        ROCKHEAD_OT_CopyVertexLocation.bl_idname,
        icon='COPYDOWN',
        text="Copy Vertex Location",
    )
    layout.operator(
        ROCKHEAD_OT_PasteVertexLocation.bl_idname,
        icon='PASTEDOWN',
        text=f"Paste Vertex Location: {tuple(ROCKHEAD_OT_CopyVertexLocation.buffer_position)}",
    )


def select_children_menu_func(self, context):
    layout = self.layout
    layout.separator()
    icon_id = _rockhead_icon_id()
    if icon_id:
        layout.operator(
            ROCKHEAD_OT_select_children.bl_idname,
            text="Select Children of Selected",
            icon_value=icon_id,
        )
    else:
        layout.operator(
            ROCKHEAD_OT_select_children.bl_idname,
            text="🗿 Select Children of Selected",
        )



register_classes = [
    ROCKHEAD_OT_AdjustPole,
    ROCKHEAD_OT_CopyVertexLocation,
    ROCKHEAD_OT_PasteVertexLocation,
    ROCKHEAD_OT_LookAtCursorOperator,
    ROCKHEAD_OT_MoveToCircumcenterOperator,
    ROCKHEAD_OT_RoundVerticesOperator,
    ROCKHEAD_OT_select_children,
    ROCKHEAD_OT_MeasureDistance
    ]

def register():
    _register_icons()
    for cls in register_classes:
        bpy.utils.register_class(cls)
    # bpy.utils.register_class(ROCKHEAD_OT_LookAtCursorOperator)
    # bpy.utils.register_class(ROCKHEAD_OT_MoveToCircumcenterOperator)
    # bpy.utils.register_class(ROCKHEAD_OT_RoundVerticesOperator)
    # bpy.utils.register_class(ROCKHEAD_OT_AdjustPole)
    # bpy.utils.register_class(ROCKHEAD_OT_select_children)
    # bpy.utils.register_class(ROCKHEAD_OT_MeasureDistance)
    bpy.types.VIEW3D_MT_snap.append(snap_menu_draw)
    bpy.types.VIEW3D_MT_snap_pie.append(snap_menu_draw)  # Add to pie menu
    bpy.types.BONE_PT_constraints.append(draw_ik_adjustpole_button)
    bpy.types.VIEW3D_MT_select_object.append(select_children_menu_func)
    # bpy.types.DATA_PT_constraints.append(draw_ik_adjustpole_button)
    

def unregister():
    bpy.types.VIEW3D_MT_snap.remove(snap_menu_draw)
    bpy.types.VIEW3D_MT_snap_pie.remove(snap_menu_draw)  # Remove from pie menu
    bpy.types.BONE_PT_constraints.remove(draw_ik_adjustpole_button)
    bpy.types.VIEW3D_MT_select_object.remove(select_children_menu_func)
    for cls in reversed(register_classes):
        bpy.utils.unregister_class(cls)
    _unregister_icons()
    # bpy.types.DATA_PT_constraints.remove(draw_ik_adjustpole_button)


# if __name__ == "__main__":
#     register()
