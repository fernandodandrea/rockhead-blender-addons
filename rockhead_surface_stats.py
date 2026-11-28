bl_info = {
    "name": "Rockhead Surface Stats",
    "author": "Fernando D'Andrea, ada²",
    "version": (0, 2, 0),
    "blender": (4, 5, 0),
    "location": "View3D > Sidebar (N) > Configurable tab",
    "description": "Face/edge statistics and selection tools (area/length ranges).",
    "category": "Mesh",
}

import bpy
import bmesh
import math
import os
import bpy.utils.previews
from bpy.props import (
    BoolProperty,
    FloatProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import AddonPreferences, Operator, Panel, PropertyGroup


DEFAULT_SIDEBAR_TAB = "Rockhead"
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


def _normalized_sidebar_tab(value):
    return value.strip() or DEFAULT_SIDEBAR_TAB


def _saved_sidebar_tab():
    addon = bpy.context.preferences.addons.get(__name__)
    if addon is None or not hasattr(addon, "preferences"):
        return DEFAULT_SIDEBAR_TAB
    return _normalized_sidebar_tab(addon.preferences.sidebar_tab)


def _update_sidebar_tab(self, context):
    panel = RH_PT_surface_stats
    is_registered = hasattr(bpy.types, panel.__name__)
    if is_registered:
        bpy.utils.unregister_class(panel)
    panel.bl_category = _normalized_sidebar_tab(self.sidebar_tab)
    if is_registered:
        bpy.utils.register_class(panel)


def _is_edit_mesh(context):
    obj = context.active_object
    return obj and obj.type == "MESH" and obj.mode == "EDIT"


class RH_SurfaceStatsPreferences(AddonPreferences):
    bl_idname = __name__

    sidebar_tab: StringProperty(
        name="Sidebar Tab",
        description=(
            "Name of the 3D View sidebar tab. Use the same name in other "
            "add-ons to group their panels"
        ),
        default=DEFAULT_SIDEBAR_TAB,
        update=_update_sidebar_tab,
    )

    def draw(self, context):
        self.layout.prop(self, "sidebar_tab")


# def _fmt(v: float) -> str:
#     if v is None:
#         return "--"
#     if abs(v) >= 100000:
#         return f"{v:.1f}"
#     return f"{v:.6f}".rstrip("0").rstrip(".")
def _group_left(int_part: str, sep: str) -> str:
    n = len(int_part)
    if n <= 3:
        return int_part
    first = n % 3 or 3
    out = [int_part[:first]]
    for i in range(first, n, 3):
        out.append(int_part[i:i+3])
    return sep.join(out)

def _fmt(v: float, *, sep: str = " ") -> str:
    if v is None:
        return "--"
    if v == 0:
        return "0"

    a = abs(v)

    if a < 1e-6:
        s = f"{v:.12f}"
    elif a >= 100_000:
        s = f"{v:.1f}"
    elif a >= 1_000:
        s = f"{v:.3f}"
    elif a >= 10:
        s = f"{v:.5f}"
    elif a >= 1:
        s = f"{v:.7f}"
    else:
        s = f"{v:.9f}"

    s = s.rstrip("0").rstrip(".")

    sign = ""
    if s.startswith("-"):
        sign = "-"
        s = s[1:]

    if "." in s:
        int_part, frac_part = s.split(".", 1)
    else:
        int_part, frac_part = s, ""

    int_part = _group_left(int_part, sep)

    return f"{sign}{int_part}.{frac_part}" if frac_part else f"{sign}{int_part}"


def _median(values):
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) * 0.5


def _stats(values):
    if not values:
        return {
            "count": 0,
            "total": 0.0,
            "min": None,
            "max": None,
            "avg": None,
            "median": None,
            "mid": None,
        }
    total = float(sum(values))
    mn = float(min(values))
    mx = float(max(values))
    avg = total / float(len(values))
    med = _median(values)
    mid = (mn + mx) * 0.5
    return {
        "count": len(values),
        "total": total,
        "min": mn,
        "max": mx,
        "avg": avg,
        "median": med,
        "mid": mid,
    }




def _quantile_value(sorted_vals, q: float):
    if not sorted_vals:
        return None
    q = 0.0 if q < 0.0 else (1.0 if q > 1.0 else q)
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    t = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - t) + float(sorted_vals[hi]) * t


def _quantile_range(values, frac: float, band: str):
    if not values:
        return None, None
    frac = 0.0 if frac < 0.0 else (1.0 if frac > 1.0 else frac)
    s = sorted(values)
    if band == "LOW":
        q0, q1 = 0.0, frac
    elif band == "MID":
        half = frac * 0.5
        q0, q1 = 0.5 - half, 0.5 + half
    elif band == "HIGH":
        q0, q1 = 1.0 - frac, 1.0
    else:
        raise ValueError("Unknown band")
    mn = _quantile_value(s, q0)
    mx = _quantile_value(s, q1)
    if mn is None or mx is None:
        return None, None
    return (mn, mx) if mn <= mx else (mx, mn)



def _get_bm(context):
    obj = context.active_object
    me = obj.data
    bm = bmesh.from_edit_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm


class RH_SurfaceStatsProps(PropertyGroup):
    ui_faces: BoolProperty(name="Faces", default=True)
    ui_edges: BoolProperty(name="Edges", default=True)

    face_min: FloatProperty(name="Min", default=0.0, min=0.0)
    face_max: FloatProperty(name="Max", default=1.0, min=0.0)
    edge_min: FloatProperty(name="Min", default=0.0, min=0.0)
    edge_max: FloatProperty(name="Max", default=1.0, min=0.0)

    face_count: StringProperty(name="Faces", default="--")
    face_total: StringProperty(name="Total", default="--")
    face_min_s: StringProperty(name="Min", default="--")
    face_max_s: StringProperty(name="Max", default="--")
    face_avg_s: StringProperty(name="Avg", default="--")
    face_med_s: StringProperty(name="Median", default="--")
    face_mid_s: StringProperty(name="Mid", default="--")

    edge_count: StringProperty(name="Edges", default="--")
    edge_total: StringProperty(name="Total", default="--")
    edge_min_s: StringProperty(name="Min", default="--")
    edge_max_s: StringProperty(name="Max", default="--")
    edge_avg_s: StringProperty(name="Avg", default="--")
    edge_med_s: StringProperty(name="Median", default="--")
    edge_mid_s: StringProperty(name="Mid", default="--")


class RH_OT_refresh_surface_stats(Operator):
    bl_idname = "rh.refresh_surface_stats"
    bl_label = "Refresh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if not _is_edit_mesh(context):
            self.report({"WARNING"}, "Must be in Edit Mode on a mesh")
            return {"CANCELLED"}

        bm = _get_bm(context)
        props = context.scene.rh_surface_stats

        face_vals = [f.calc_area() for f in bm.faces if f.select]
        edge_vals = [e.calc_length() for e in bm.edges if e.select]

        fs = _stats(face_vals)
        es = _stats(edge_vals)

        props.face_count = str(fs["count"])
        props.face_total = _fmt(fs["total"])
        props.face_min_s = _fmt(fs["min"])
        props.face_max_s = _fmt(fs["max"])
        props.face_avg_s = _fmt(fs["avg"])
        props.face_med_s = _fmt(fs["median"])
        props.face_mid_s = _fmt(fs["mid"])

        props.edge_count = str(es["count"])
        props.edge_total = _fmt(es["total"])
        props.edge_min_s = _fmt(es["min"])
        props.edge_max_s = _fmt(es["max"])
        props.edge_avg_s = _fmt(es["avg"])
        props.edge_med_s = _fmt(es["median"])
        props.edge_mid_s = _fmt(es["mid"])

        if fs["min"] is not None:
            props.face_min = fs["min"]
            props.face_max = fs["max"]
        if es["min"] is not None:
            props.edge_min = es["min"]
            props.edge_max = es["max"]

        return {"FINISHED"}


def _select_faces_by_area(context, mn, mx, mode):
    bm = _get_bm(context)
    if mode == "FILTER_SELECTED":
        candidates = [f for f in bm.faces if f.select]
        for f in candidates:
            a = f.calc_area()
            f.select = (mn <= a <= mx)
    elif mode == "ADD_FROM_MESH":
        for f in bm.faces:
            a = f.calc_area()
            if mn <= a <= mx:
                f.select = True
    else:
        raise ValueError("Unknown mode")
    bmesh.update_edit_mesh(context.active_object.data, loop_triangles=False, destructive=False)


def _select_edges_by_length(context, mn, mx, mode):
    bm = _get_bm(context)
    if mode == "FILTER_SELECTED":
        candidates = [e for e in bm.edges if e.select]
        for e in candidates:
            l = e.calc_length()
            e.select = (mn <= l <= mx)
    elif mode == "ADD_FROM_MESH":
        for e in bm.edges:
            l = e.calc_length()
            if mn <= l <= mx:
                e.select = True
    else:
        raise ValueError("Unknown mode")
    bmesh.update_edit_mesh(context.active_object.data, loop_triangles=False, destructive=False)


class RH_OT_select_faces_area_filter(Operator):
    bl_idname = "rh.select_faces_area_filter"
    bl_label = "Filter Selected Faces"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if not _is_edit_mesh(context):
            return {"CANCELLED"}
        props = context.scene.rh_surface_stats
        mn, mx = sorted((props.face_min, props.face_max))
        _select_faces_by_area(context, mn, mx, "FILTER_SELECTED")
        bpy.ops.rh.refresh_surface_stats()
        return {"FINISHED"}


class RH_OT_select_faces_area_add(Operator):
    bl_idname = "rh.select_faces_area_add"
    bl_label = "Add Faces From Mesh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if not _is_edit_mesh(context):
            return {"CANCELLED"}
        props = context.scene.rh_surface_stats
        mn, mx = sorted((props.face_min, props.face_max))
        _select_faces_by_area(context, mn, mx, "ADD_FROM_MESH")
        bpy.ops.rh.refresh_surface_stats()
        return {"FINISHED"}


class RH_OT_select_edges_len_filter(Operator):
    bl_idname = "rh.select_edges_len_filter"
    bl_label = "Filter Selected Edges"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if not _is_edit_mesh(context):
            return {"CANCELLED"}
        props = context.scene.rh_surface_stats
        mn, mx = sorted((props.edge_min, props.edge_max))
        _select_edges_by_length(context, mn, mx, "FILTER_SELECTED")
        bpy.ops.rh.refresh_surface_stats()
        return {"FINISHED"}


class RH_OT_select_edges_len_add(Operator):
    bl_idname = "rh.select_edges_len_add"
    bl_label = "Add Edges From Mesh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if not _is_edit_mesh(context):
            return {"CANCELLED"}
        props = context.scene.rh_surface_stats
        mn, mx = sorted((props.edge_min, props.edge_max))
        _select_edges_by_length(context, mn, mx, "ADD_FROM_MESH")
        bpy.ops.rh.refresh_surface_stats()
        return {"FINISHED"}




class RH_OT_select_faces_area_quantile(Operator):
    bl_idname = "rh.select_faces_area_quantile"
    bl_label = "Filter Selected Faces (Quantile Band)"
    bl_options = {"REGISTER", "UNDO"}

    fraction: FloatProperty(name="Fraction", default=0.5, min=0.0, max=1.0)
    band: StringProperty(name="Band", default="MID")

    def execute(self, context):
        if not _is_edit_mesh(context):
            return {"CANCELLED"}

        bm = _get_bm(context)
        candidates = [f for f in bm.faces if f.select]
        vals = [f.calc_area() for f in candidates]

        mn, mx = _quantile_range(vals, self.fraction, self.band)
        if mn is None:
            return {"FINISHED"}

        for f in candidates:
            a = f.calc_area()
            f.select = (mn <= a <= mx)

        bmesh.update_edit_mesh(context.active_object.data, loop_triangles=False, destructive=False)
        bpy.ops.rh.refresh_surface_stats()
        return {"FINISHED"}


class RH_OT_select_edges_len_quantile(Operator):
    bl_idname = "rh.select_edges_len_quantile"
    bl_label = "Filter Selected Edges (Quantile Band)"
    bl_options = {"REGISTER", "UNDO"}

    fraction: FloatProperty(name="Fraction", default=0.5, min=0.0, max=1.0)
    band: StringProperty(name="Band", default="MID")

    def execute(self, context):
        if not _is_edit_mesh(context):
            return {"CANCELLED"}

        bm = _get_bm(context)
        candidates = [e for e in bm.edges if e.select]
        vals = [e.calc_length() for e in candidates]

        mn, mx = _quantile_range(vals, self.fraction, self.band)
        if mn is None:
            return {"FINISHED"}

        for e in candidates:
            l = e.calc_length()
            e.select = (mn <= l <= mx)

        bmesh.update_edit_mesh(context.active_object.data, loop_triangles=False, destructive=False)
        bpy.ops.rh.refresh_surface_stats()
        return {"FINISHED"}



class RH_PT_surface_stats(Panel):
    bl_label = "Rockhead Surface Stats"
    bl_idname = "RH_PT_surface_stats"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = DEFAULT_SIDEBAR_TAB

    @classmethod
    def poll(cls, context):
        return _is_edit_mesh(context)

    def draw_header(self, context):
        icon_id = _rockhead_icon_id()
        if icon_id:
            self.layout.label(text="", icon_value=icon_id)
        else:
            self.layout.label(text="🗿")

    def draw(self, context):
        layout = self.layout
        props = context.scene.rh_surface_stats

        row = layout.row(align=True)
        row.operator("rh.refresh_surface_stats", text="Refresh", icon="FILE_REFRESH")

        row = layout.row(align=True)
        row.prop(props, "ui_faces", text="Face Area (selected)", emboss=False, icon=("TRIA_DOWN" if props.ui_faces else "TRIA_RIGHT"))
        if props.ui_faces:
            box = layout.box()
            col = box.column(align=True)

            grid = col.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=False, align=True)
            grid.label(text="Count"); grid.label(text=props.face_count)
            grid.label(text="Total"); grid.label(text=props.face_total)
            grid.label(text="Min"); grid.label(text=props.face_min_s)
            grid.label(text="Max"); grid.label(text=props.face_max_s)
            grid.label(text="Avg"); grid.label(text=props.face_avg_s)
            grid.label(text="Median"); grid.label(text=props.face_med_s)
            grid.label(text="Mid"); grid.label(text=props.face_mid_s)

            col.separator()
            row = col.row(align=True)
            row.prop(props, "face_min")
            row.prop(props, "face_max")
            row = col.row(align=True)
            row.operator("rh.select_faces_area_filter", text="Filter selection")
            row.operator("rh.select_faces_area_add", text="Add from mesh")

            qbox = col.box()
            qbox.label(text="Quantile bands (filter selected)")
            row = qbox.row(align=True)
            row.label(text="50%")
            op = row.operator("rh.select_faces_area_quantile", text="Small")
            op.fraction = 0.5
            op.band = "LOW"
            op = row.operator("rh.select_faces_area_quantile", text="Middle")
            op.fraction = 0.5
            op.band = "MID"
            op = row.operator("rh.select_faces_area_quantile", text="Large")
            op.fraction = 0.5
            op.band = "HIGH"
            row = qbox.row(align=True)
            row.label(text="33.3%")
            op = row.operator("rh.select_faces_area_quantile", text="Small")
            op.fraction = 0.3333333333333333
            op.band = "LOW"
            op = row.operator("rh.select_faces_area_quantile", text="Middle")
            op.fraction = 0.3333333333333333
            op.band = "MID"
            op = row.operator("rh.select_faces_area_quantile", text="Large")
            op.fraction = 0.3333333333333333
            op.band = "HIGH"
            row = qbox.row(align=True)
            row.label(text="25%")
            op = row.operator("rh.select_faces_area_quantile", text="Small")
            op.fraction = 0.25
            op.band = "LOW"
            op = row.operator("rh.select_faces_area_quantile", text="Middle")
            op.fraction = 0.25
            op.band = "MID"
            op = row.operator("rh.select_faces_area_quantile", text="Large")
            op.fraction = 0.25
            op.band = "HIGH"
            row = qbox.row(align=True)
            row.label(text="10%")
            op = row.operator("rh.select_faces_area_quantile", text="Small")
            op.fraction = 0.1
            op.band = "LOW"
            op = row.operator("rh.select_faces_area_quantile", text="Middle")
            op.fraction = 0.1
            op.band = "MID"
            op = row.operator("rh.select_faces_area_quantile", text="Large")
            op.fraction = 0.1
            op.band = "HIGH"
        row = layout.row(align=True)
        row.prop(props, "ui_edges", text="Edge Length (selected)", emboss=False, icon=("TRIA_DOWN" if props.ui_edges else "TRIA_RIGHT"))
        if props.ui_edges:
            box = layout.box()
            col = box.column(align=True)

            grid = col.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=False, align=True)
            grid.label(text="Count"); grid.label(text=props.edge_count)
            grid.label(text="Total"); grid.label(text=props.edge_total)
            grid.label(text="Min"); grid.label(text=props.edge_min_s)
            grid.label(text="Max"); grid.label(text=props.edge_max_s)
            grid.label(text="Avg"); grid.label(text=props.edge_avg_s)
            grid.label(text="Median"); grid.label(text=props.edge_med_s)
            grid.label(text="Mid"); grid.label(text=props.edge_mid_s)

            col.separator()
            row = col.row(align=True)
            row.prop(props, "edge_min")
            row.prop(props, "edge_max")
            row = col.row(align=True)
            row.operator("rh.select_edges_len_filter", text="Filter selection")
            row.operator("rh.select_edges_len_add", text="Add from mesh")

            qbox = col.box()
            qbox.label(text="Quantile bands (filter selected)")
            row = qbox.row(align=True)
            row.label(text="50%")
            op = row.operator("rh.select_edges_len_quantile", text="Small")
            op.fraction = 0.5
            op.band = "LOW"
            op = row.operator("rh.select_edges_len_quantile", text="Middle")
            op.fraction = 0.5
            op.band = "MID"
            op = row.operator("rh.select_edges_len_quantile", text="Large")
            op.fraction = 0.5
            op.band = "HIGH"
            row = qbox.row(align=True)
            row.label(text="33.3%")
            op = row.operator("rh.select_edges_len_quantile", text="Small")
            op.fraction = 0.3333333333333333
            op.band = "LOW"
            op = row.operator("rh.select_edges_len_quantile", text="Middle")
            op.fraction = 0.3333333333333333
            op.band = "MID"
            op = row.operator("rh.select_edges_len_quantile", text="Large")
            op.fraction = 0.3333333333333333
            op.band = "HIGH"
            row = qbox.row(align=True)
            row.label(text="25%")
            op = row.operator("rh.select_edges_len_quantile", text="Small")
            op.fraction = 0.25
            op.band = "LOW"
            op = row.operator("rh.select_edges_len_quantile", text="Middle")
            op.fraction = 0.25
            op.band = "MID"
            op = row.operator("rh.select_edges_len_quantile", text="Large")
            op.fraction = 0.25
            op.band = "HIGH"
            row = qbox.row(align=True)
            row.label(text="10%")
            op = row.operator("rh.select_edges_len_quantile", text="Small")
            op.fraction = 0.1
            op.band = "LOW"
            op = row.operator("rh.select_edges_len_quantile", text="Middle")
            op.fraction = 0.1
            op.band = "MID"
            op = row.operator("rh.select_edges_len_quantile", text="Large")
            op.fraction = 0.1
            op.band = "HIGH"



core_classes = (
    RH_SurfaceStatsPreferences,
    RH_SurfaceStatsProps,
    RH_OT_refresh_surface_stats,
    RH_OT_select_faces_area_filter,
    RH_OT_select_faces_area_add,
    RH_OT_select_faces_area_quantile,
    RH_OT_select_edges_len_filter,
    RH_OT_select_edges_len_add,
    RH_OT_select_edges_len_quantile,
)


def register():
    _register_icons()
    for c in core_classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.rh_surface_stats = PointerProperty(type=RH_SurfaceStatsProps)
    RH_PT_surface_stats.bl_category = _saved_sidebar_tab()
    bpy.utils.register_class(RH_PT_surface_stats)


def unregister():
    if hasattr(bpy.types, RH_PT_surface_stats.__name__):
        bpy.utils.unregister_class(RH_PT_surface_stats)
    if hasattr(bpy.types.Scene, "rh_surface_stats"):
        del bpy.types.Scene.rh_surface_stats
    for c in reversed(core_classes):
        bpy.utils.unregister_class(c)
    _unregister_icons()


if __name__ == "__main__":
    register()
