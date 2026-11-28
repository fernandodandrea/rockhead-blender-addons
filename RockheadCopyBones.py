bl_info = {
    "name": "Rockhead Bone Clipboard (4.5+)",
    "author": "ada² and Fernando D'Andrea",
    "version": (0, 4, 6),
    "blender": (4, 5, 0),
    "location": "Edit Mode > Right-click context menu",
    "description": "Copy/paste selected bones between rigs/files via system clipboard (JSON). Preserves parenting, bone collections, custom props, and pose constraints (best effort).",
    "category": "Rigging",
}

import bpy
import json
import os
import bpy.utils.previews
from bpy.types import Operator, Menu
from mathutils import Vector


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


# --- JSON-safe coercion helpers ---
def _to_jsonable(v):
    import math
    from mathutils import Vector, Euler, Quaternion, Color
    from numbers import Number

    if v is None or isinstance(v, (bool, int, float, str)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        return v

    if isinstance(v, (Vector, Euler, Quaternion, Color)):
        return [_to_jsonable(x) for x in v]

    try:
        if hasattr(v, '__iter__') and not isinstance(v, (str, bytes)):
            return [_to_jsonable(x) for x in v]
    except Exception:
        pass

    if isinstance(v, dict):
        return {k: _to_jsonable(val) for k, val in v.items()}

    return str(v)


ADDON_VERSION = "0.4.5"

def _active_edit_armature(context):
    ob = context.object
    if not ob or ob.type != 'ARMATURE' or context.mode != 'EDIT_ARMATURE':
        return None, None
    arm = ob.data
    return ob, arm

def _iter_selected_edit_bones(context):
    ob, arm = _active_edit_armature(context)
    if not ob:
        return []
    return [b for b in ob.data.edit_bones if b.select]

def _bone_custom_props_idprops(datablock):
    rna_keys = set(datablock.bl_rna.properties.keys())
    out = {}
    for k in datablock.keys():
        if k in rna_keys:
            continue
        try:
            out[k] = _to_jsonable(datablock[k])
        except Exception:
            pass
    return out

def _posebone_custom_props(pb):
    return _bone_custom_props_idprops(pb)

def _editbone_custom_props(eb):
    return _bone_custom_props_idprops(eb)

def _bone_collections_supported(arm):
    return hasattr(arm, "collections") and hasattr(arm.collections, "new")

def _bone_collections_of_editbone(arm, eb):
    # On 4.x a bone can belong to multiple collections
    # In Edit Mode, membership is accessible via eb.collections
    names = []
    if hasattr(eb, "collections"):
        for bc in eb.collections:
            names.append(bc.name)
    return names

def _ensure_bone_collections(arm, names):
    created = []
    if not _bone_collections_supported(arm):
        return created
    for n in names:
        try:
            if arm.collections.get(n) is None:
                arm.collections.new(n)
                created.append(n)
        except Exception:
            pass
    return created

def _assign_editbone_to_collections(arm, eb, names):
    # In Blender 4.x, assignment is done via BoneCollection.assign()
    if not _bone_collections_supported(arm):
        return
    for n in names:
        try:
            bc = arm.collections.get(n)
            if bc is not None:
                bc.assign(eb)
        except Exception:
            # Some builds may require being in Edit Mode (we are)
            pass

def _serialize_constraints_from_posebone(src_obj, pb, selected_names_set):
    data = []
    for c in pb.constraints:
        try:
            cdict = {
                "type": c.type,
                # Space settings
                "owner_space": getattr(c, "owner_space", None),
                "target_space": getattr(c, "target_space", None),
                # Common numeric toggles/limits copied generically
                "props": {},
                # Target wiring
                "target_kind": None,           # "SELF", "OBJECT", or None
                "target_object_name": None,
                "subtarget": getattr(c, "subtarget", None),
            }
            # Try to copy simple properties (skip RNA, nested ID pointers)
            for prop in c.bl_rna.properties:
                if prop.is_readonly:
                    continue
                if prop.identifier in {"rna_type", "name", "type", "target", "subtarget", "owner_space", "target_space"}:
                    continue
                try:
                    val = getattr(c, prop.identifier)
                    cdict["props"][prop.identifier] = _to_jsonable(val)
                except Exception:
                    pass

            tgt = getattr(c, "target", None)
            if tgt is None:
                cdict["target_kind"] = None
            else:
                if tgt == src_obj:
                    cdict["target_kind"] = "SELF"
                else:
                    cdict["target_kind"] = "OBJECT"
                    cdict["target_object_name"] = tgt.name

            data.append(cdict)
        except Exception:
            # Be defensive; skip malformed constraints
            pass
    return data

def _serialize_selection(context):
    ob, arm = _active_edit_armature(context)
    if not ob:
        raise RuntimeError("No armature in Edit Mode.")
    sel = _iter_selected_edit_bones(context)
    if not sel:
        raise RuntimeError("No bones selected.")

    # Build a name set for later constraint filtering
    selected_names = {b.name for b in sel}

    # Collect edit-bone geometry and props
    bones_dump = []
    for eb in sel:
        item = {
            "name": eb.name,
            "head": list(eb.head),
            "tail": list(eb.tail),
            "roll": eb.roll,
            "use_connect": eb.use_connect,
            "use_inherit_rotation": eb.use_inherit_rotation,
            "inherit_scale": eb.inherit_scale,  # 'FULL', 'ALIGNED', etc.
            "use_local_location": eb.use_local_location,
            "parent": eb.parent.name if eb.parent else None,
            "collections": _bone_collections_of_editbone(arm, eb),
            "custom_props_editbone": _editbone_custom_props(eb),
        }
        bones_dump.append(item)

    # Collect pose-layer data that refer to selected bones
    constraints_dump = {}
    pose_custom_props = {}
    if ob.pose:
        for name in selected_names:
            pb = ob.pose.bones.get(name)
            if not pb:
                continue
            constraints_dump[name] = _serialize_constraints_from_posebone(ob, pb, selected_names)
            pose_custom_props[name] = _posebone_custom_props(pb)

    payload = {
        "schema": "bone-clipboard",
        "version": ADDON_VERSION,
        "blender": ".".join(map(str, bpy.app.version)),
        "armature_name": ob.name,
        "bones": bones_dump,
        "pose_constraints": constraints_dump,
        "pose_custom_props": pose_custom_props,
    }
    return payload

def _unique_name(data_names_set, arm, base):
    name = base
    i = 1
    while name in data_names_set or name in arm.edit_bones:
        suffix = f".{i:03d}"
        name = base + suffix
        i += 1
    return name

def _make_edit_bones_from_dump(context, payload, missing_policy):
    ob, arm = _active_edit_armature(context)
    if not ob:
        raise RuntimeError("No armature in Edit Mode.")

    dump_bones = payload["bones"]
    # First pass: create bones with unique names, capture mapping
    name_map = {}
    existing_names = set(b.name for b in arm.edit_bones)
    created = []

    for bdat in dump_bones:
        base = bdat["name"]
        newname = _unique_name(existing_names, arm, base)
        existing_names.add(newname)
        eb = arm.edit_bones.new(newname)
        # store mapping
        name_map[base] = newname
        created.append((eb, bdat))

    # Second pass: set transforms and parenting
    for eb, bdat in created:
        eb.head = Vector(bdat["head"])
        eb.tail = Vector(bdat["tail"])
        eb.roll = bdat.get("roll", 0.0)
        eb.use_inherit_rotation = bdat.get("use_inherit_rotation", True)
        eb.inherit_scale = bdat.get("inherit_scale", 'FULL')
        eb.use_local_location = bdat.get("use_local_location", False)
        # parenting
        p = bdat.get("parent")
        if p:
            p_new = name_map.get(p) or (p if p in arm.edit_bones else None)
            if p_new:
                eb.parent = arm.edit_bones[p_new]
                eb.use_connect = bool(bdat.get("use_connect", False))

    # Bone collections
    all_collections = set()
    for _, bdat in created:
        for cname in bdat.get("collections", []):
            all_collections.add(cname)
    if all_collections:
        _ensure_bone_collections(arm, all_collections)
        for eb, bdat in created:
            for cname in bdat.get("collections", []):
                try:
                    _assign_editbone_to_collections(arm, eb, [cname])
                except Exception:
                    pass

    # Edit-bone custom props
    for eb, bdat in created:
        for k, v in bdat.get("custom_props_editbone", {}).items():
            try:
                eb[k] = v
            except Exception:
                pass

    return name_map, [eb for eb, _ in created]

def _collect_missing_targets_report(context, payload, name_map):
    # Determine if constraints reference missing bones; used to decide dialog
    ob_dst, arm = _active_edit_armature(context)
    if not ob_dst:  # shouldn't happen
        return (0, 0)
    pose_c = payload.get("pose_constraints", {})
    missing_bone_refs = 0
    external_targets = 0
    for src_name, clist in pose_c.items():
        dst_name = name_map.get(src_name, src_name)
        for cd in clist:
            tgt_kind = cd.get("target_kind")
            tgt_obj_name = cd.get("target_object_name")
            sub = cd.get("subtarget")
            if tgt_kind == "OBJECT":
                # laissez faire: keep if object exists, count otherwise
                if tgt_obj_name not in bpy.data.objects:
                    external_targets += 1
            elif tgt_kind == "SELF":
                if sub and sub not in name_map and sub not in ob_dst.data.bones:
                    missing_bone_refs += 1
            else:
                # No target but subtarget specified is still a missing ref
                if sub:
                    if sub not in name_map and sub not in ob_dst.data.bones:
                        missing_bone_refs += 1
    return (missing_bone_refs, external_targets)

def _apply_pose_extras(context, payload, name_map, missing_policy, self_report):
    # Switch to Pose Mode to add constraints and pose custom props
    ob, arm = _active_edit_armature(context)
    if not ob:
        raise RuntimeError("No armature in Edit Mode.")
    # Leave Edit Mode -> Pose
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.mode_set(mode='POSE')

    pose_constraints = payload.get("pose_constraints", {})
    pose_custom_props = payload.get("pose_custom_props", {})
    src_arm_name = payload.get("armature_name")

    # Pose custom props
    for src_name, props in pose_custom_props.items():
        dst_name = name_map.get(src_name, src_name)
        pb = ob.pose.bones.get(dst_name)
        if not pb:
            continue
        for k, v in props.items():
            try:
                pb[k] = v
            except Exception as ex:
                self_report({'WARNING'}, f"Pose custom prop '{k}' on '{dst_name}' skipped: {ex}")

    # Constraints
    for src_name, clist in pose_constraints.items():
        dst_name = name_map.get(src_name, src_name)
        pb = ob.pose.bones.get(dst_name)
        if not pb:
            self_report({'WARNING'}, f"Pose bone '{dst_name}' not found for constraints.")
            continue
        for cd in clist:
            try:
                c = pb.constraints.new(type=cd.get("type", "COPY_LOCATION"))
                # Rebind targets
                tgt_kind = cd.get("target_kind")
                tgt_obj_name = cd.get("target_object_name")
                sub = cd.get("subtarget")

                if tgt_kind == "OBJECT":
                    # laissez faire: try to keep if object exists
                    tgt = bpy.data.objects.get(tgt_obj_name)
                    if tgt is None:
                        c.target = None
                        if sub:
                            c.subtarget = "" if hasattr(c, 'subtarget') else None
                        self_report({'WARNING'}, f"External target '{tgt_obj_name}' not found for constraint on '{dst_name}'. Left empty.")
                    else:
                        c.target = tgt
                        if sub:
                            # If object is an armature and has that bone, keep it
                            if tgt.type == 'ARMATURE' and (sub in tgt.data.bones):
                                c.subtarget = sub if hasattr(c, 'subtarget') else None
                            else:
                                c.subtarget = "" if hasattr(c, 'subtarget') else None
                                if tgt.type == 'ARMATURE':
                                    self_report({'WARNING'}, f"Bone '{sub}' not found in object '{tgt_obj_name}' for constraint on '{dst_name}'.")
                elif tgt_kind == "SELF":
                    # Either point to self (destination armature) or leave empty per policy if subtarget missing
                    if hasattr(c, 'target'): c.target = ob
                    else:
                        self_report({'WARNING'}, f"Constraint '{c.type}' on '{dst_name}' has no target property; props restored, target skipped.")
                    final_sub = sub
                    if sub:
                        if sub in name_map:
                            final_sub = name_map[sub]
                        elif sub in ob.data.bones:
                            final_sub = sub
                        else:
                            # Missing subtarget
                            if missing_policy == 'EMPTY':
                                final_sub = ""
                                self_report({'WARNING'}, f"Missing bone '{sub}' for constraint on '{dst_name}'. Left empty.")
                            elif missing_policy == 'KEEP_SOURCE':
                                # Try to keep source object by name if present
                                src_obj = bpy.data.objects.get(src_arm_name)
                                if src_obj:
                                    c.target = src_obj
                                    final_sub = sub if sub in src_obj.data.bones else ""
                                    if final_sub == "":
                                        self_report({'WARNING'}, f"Bone '{sub}' not found in kept source '{src_arm_name}' for constraint on '{dst_name}'.")
                                else:
                                    final_sub = ""
                                    self_report({'WARNING'}, f"Source armature '{src_arm_name}' not found; left constraint on '{dst_name}' empty.")
                            else:
                                # Shouldn't reach; ASK handled earlier
                                final_sub = ""
                    c.subtarget = final_sub if hasattr(c, 'subtarget') else None
                else:
                    # No target; leave empty
                    pass

                # Restore spaces
                if cd.get("owner_space") is not None:
                    try: c.owner_space = cd["owner_space"]
                    except Exception: pass
                if cd.get("target_space") is not None:
                    try: c.target_space = cd["target_space"]
                    except Exception: pass

                # Restore simple properties
                for k, v in cd.get("props", {}).items():
                    try:
                        setattr(c, k, v)
                    except Exception:
                        # Ignore properties that don't exist on this Blender build/constraint
                        pass

            except Exception as ex:
                self_report({'WARNING'}, f"Constraint on '{dst_name}' skipped: {ex}")

    # Return to Edit Mode
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.mode_set(mode='EDIT')

class ARMATURE_OT_copy_bones_to_clipboard(Operator):
    bl_idname = "armature.copy_bones_to_clipboard"
    bl_label = "Copy Bones to Clipboard"
    bl_description = "Copy selected bones (Edit Mode) to system clipboard as JSON"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            payload = _serialize_selection(context)
        except Exception as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}
        text = json.dumps(payload, ensure_ascii=False)
        context.window_manager.clipboard = text
        self.report({'INFO'}, f"Copied {len(payload['bones'])} bone(s) to clipboard.")
        return {'FINISHED'}

class ARMATURE_OT_paste_bones_from_clipboard(Operator):
    bl_idname = "armature.paste_bones_from_clipboard"
    bl_label = "Paste Bones from Clipboard"
    bl_description = "Paste bones from system clipboard JSON into active armature (Edit Mode)"
    bl_options = {'REGISTER', 'UNDO'}

    missing_target_policy: bpy.props.EnumProperty(
        name="Missing Target Policy",
        items=[
            ('ASK', "Ask", "Ask what to do with constraints that reference missing bones"),
            ('EMPTY', "Leave Empty", "Clear target/subtarget if referenced bones are missing"),
            ('KEEP_SOURCE', "Keep Source", "Keep pointing to the source armature object (if present)"),
        ],
        default='ASK'
    )

    _pending_payload = None
    _missing_bone_refs = 0
    _external_targets_missing = 0

    def invoke(self, context, event):
        # Parse clipboard and pre-scan for missing targets, so ASK can show a meaningful dialog
        try:
            text = context.window_manager.clipboard
            payload = json.loads(text)
            if payload.get("schema") != "bone-clipboard":
                self.report({'ERROR'}, "Clipboard does not contain bone-clipboard JSON.")
                return {'CANCELLED'}
            self._pending_payload = payload
        except Exception as ex:
            self.report({'ERROR'}, f"Invalid clipboard JSON: {ex}")
            return {'CANCELLED'}

        # Need an armature in Edit Mode
        ob, arm = _active_edit_armature(context)
        if not ob:
            self.report({'ERROR'}, "No armature in Edit Mode.")
            return {'CANCELLED'}

        # Quick dry-run to compute missing refs after name mapping (names may collide)
        # We must fabricate a temporary name_map assuming unique names (no collisions yet).
        # We'll recompute mapping for real in execute; this is only to inform the dialog.
        temp_name_map = {}
        for bd in self._pending_payload.get("bones", []):
            base = bd["name"]
            temp_name_map[base] = base if base not in arm.edit_bones else base + ".001"

        self._missing_bone_refs, self._external_targets_missing = _collect_missing_targets_report(context, self._pending_payload, temp_name_map)

        if self.missing_target_policy == 'ASK':
            return context.window_manager.invoke_props_dialog(self, width=420)
        return self.execute(context)

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text=f"Bones in clipboard: {len(self._pending_payload.get('bones', []))}")
        row = col.row()
        row.label(text=f"Constraints referencing missing bones: {self._missing_bone_refs}")
        row = col.row()
        row.label(text=f"Missing external objects (kept laissez‑faire): {self._external_targets_missing}")
        col.separator()
        col.prop(self, "missing_target_policy", expand=True)

    def execute(self, context):
        try:
            payload = self._pending_payload
            if not payload:
                # If executed directly (no invoke), parse now
                text = context.window_manager.clipboard
                payload = json.loads(text)
                if payload.get("schema") != "bone-clipboard":
                    self.report({'ERROR'}, "Clipboard does not contain bone-clipboard JSON.")
                    return {'CANCELLED'}

            # Create bones (Edit Mode)
            name_map, created_ebones = _make_edit_bones_from_dump(context, payload, self.missing_target_policy)

            # Post: constraints + pose custom props (switch modes safely)
            def _report(level, msg):
                self.report(level, msg)

            _apply_pose_extras(context, payload, name_map, self.missing_target_policy, _report)

            self.report({'INFO'}, f"Pasted {len(created_ebones)} bone(s).")
            return {'FINISHED'}

        except RuntimeError as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}
        except Exception as ex:
            # Deep safety: no raw trace to user
            self.report({'ERROR'}, f"Paste failed: {ex}")
            return {'CANCELLED'}

# Context menu integration (Edit Armature)
def menu_func_edit_armature(self, context):
    layout = self.layout
    layout.separator()
    icon_id = _rockhead_icon_id()
    if icon_id:
        layout.label(text="Rockhead Bone Clipboard", icon_value=icon_id)
    else:
        layout.label(text="🗿 Rockhead Bone Clipboard")
    row = layout.row()
    row.operator(ARMATURE_OT_copy_bones_to_clipboard.bl_idname, text="Copy Bones", icon='COPYDOWN')
    row = layout.row()
    row.operator(ARMATURE_OT_paste_bones_from_clipboard.bl_idname, text="Paste Bones", icon='PASTEDOWN')

classes = (
    ARMATURE_OT_copy_bones_to_clipboard,
    ARMATURE_OT_paste_bones_from_clipboard,
)

def register():
    _register_icons()
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.VIEW3D_MT_armature_context_menu.append(menu_func_edit_armature)

def unregister():
    bpy.types.VIEW3D_MT_armature_context_menu.remove(menu_func_edit_armature)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    _unregister_icons()

if __name__ == "__main__":
    register()
    
