bl_info = {
    "name": "Rockhead Mesh Tools",
    "author": "Fernando D'Andrea, ada²",
    "version": (0, 1, 21),
    "blender": (5, 0, 0),
    "location": "View3D > Edit Mode > Mesh menu > Rockhead",
    "description": "Tessellation, planarization and relax tools for meshes.",
    "category": "Mesh",
}


import bpy
import bmesh
import os
import random
import bpy.utils.previews
from mathutils import Vector
from bpy.props import BoolProperty, FloatProperty, IntProperty
from bpy.types import Operator, Menu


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


def _is_edit_mesh(context):
    obj = context.active_object
    return obj and obj.type == "MESH" and obj.mode == "EDIT"


def _get_bm(context):
    obj = context.active_object
    me = obj.data
    bm = bmesh.from_edit_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm


def _ordered_face_edges(face):
    return [loop.edge for loop in face.loops]


def _subdivide_edge_midpoint_vert_index(bm, edge):
    if not edge or not edge.is_valid:
        return None

    # Armazenamos os vértices originais para identificar o novo
    endpoints = {v for v in edge.verts}
    
    # Executa a subdivisão
    res = bmesh.ops.subdivide_edges(bm, edges=[edge], cuts=1, use_grid_fill=False)
    
    # Importante: Atualizar a tabela de busca IMEDIATAMENTE
    bm.verts.ensure_lookup_table()
    
    # O operador subdivide_edges retorna a nova geometria em 'geom_split' ou 'geom'
    geom = res.get('geom_split', []) + res.get('geom', [])
    
    for g in geom:
        if isinstance(g, bmesh.types.BMVert) and g.is_valid:
            if g not in endpoints:
                return g.index
    return None


def _cleanup_degenerate(bm, eps=1e-6):
    try:
        bmesh.ops.dissolve_degenerate(bm, dist=eps, edges=bm.edges, verts=bm.verts)
    except Exception:
        pass
    try:
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if e.is_valid and e.is_wire], context="EDGES")
    except Exception:
        pass


class RH_OT_tessellate_eccentricity(Operator):
    bl_idname = "rh.tessellate_eccentricity"
    bl_label = "Tessellate by Eccentricity"
    bl_options = {"REGISTER", "UNDO"}

    only_quads: BoolProperty(name="Only Quads", default=False)

    def execute(self, context):
        if not _is_edit_mesh(context):
            return {"CANCELLED"}

        bm = _get_bm(context)
        # Coletamos os índices para evitar problemas com geometria invalidada no loop
        face_indices = [f.index for f in bm.faces if f.select]
        
        if self.only_quads:
            face_indices = [idx for idx in face_indices if len(bm.faces[idx].verts) == 4]
            
        if not face_indices:
            return {"CANCELLED"}

        try:
            for f_idx in face_indices:
                bm.faces.ensure_lookup_table()
                if f_idx >= len(bm.faces): continue
                f = bm.faces[f_idx]
                if not f.is_valid: continue
                
                edges = _ordered_face_edges(f)
                n = len(edges)
                if n < 4 or (n % 2) != 0: continue

                pairs = []
                for i in range(n // 2):
                    e1, e2 = edges[i], edges[i + n // 2]
                    if not (e1.is_valid and e2.is_valid): continue
                    m1 = (e1.verts[0].co + e1.verts[1].co) * 0.5
                    m2 = (e2.verts[0].co + e2.verts[1].co) * 0.5
                    pairs.append(((m1 - m2).length, e1.index, e2.index))
                
                if not pairs: continue
                pairs.sort(key=lambda t: t[0])
                _, e1_idx, e2_idx = pairs[0]

                # Pegamos as arestas via índice para segurança
                bm.edges.ensure_lookup_table()
                e1, e2 = bm.edges[e1_idx], bm.edges[e2_idx]

                v1_idx = _subdivide_edge_midpoint_vert_index(bm, e1)
                v2_idx = _subdivide_edge_midpoint_vert_index(bm, e2)
                
                bm.verts.ensure_lookup_table()
                v1 = bm.verts[v1_idx] if v1_idx is not None else None
                v2 = bm.verts[v2_idx] if v2_idx is not None else None
                
                if v1 and v2:
                    bmesh.ops.connect_verts(bm, verts=[v1, v2])

            _cleanup_degenerate(bm)
        finally:
            bmesh.update_edit_mesh(context.active_object.data, loop_triangles=True, destructive=True)

        return {"FINISHED"}


class RH_OT_tessellate_random_vertex_dupe(Operator):
    bl_idname = "rh.tessellate_random_vertex_dupe"
    bl_label = "Tessellate by Random Vertex Dupe"
    bl_options = {"REGISTER", "UNDO"}

    seed: IntProperty(name="Seed", default=0, min=0)
    use_seed: BoolProperty(name="Use Seed", default=False)
    merge_midpoints: BoolProperty(name="Merge Midpoints", default=True)
    epsilon: FloatProperty(name="Degenerate Cleanup Epsilon", default=1e-6, min=0.0, max=1e-3)

    def execute(self, context):
        if not _is_edit_mesh(context):
            return {"CANCELLED"}

        if self.use_seed: random.seed(self.seed)

        bm = _get_bm(context)
        bm.verts.ensure_lookup_table()
        selected_idx = [v.index for v in bm.verts if v.select]

        for vi in selected_idx:
            bm.verts.ensure_lookup_table()
            if vi >= len(bm.verts):
                continue
            v = bm.verts[vi]
            if not v.is_valid:
                continue

            internal_edges = [e for e in v.link_edges if e.is_valid and len(e.link_faces) == 2]
            if len(internal_edges) < 2:
                continue

            e1 = random.choice(internal_edges)
            if not e1.is_valid:
                continue

            candidate_edges = [
                e for f in e1.link_faces for e in f.edges
                if e is not e1 and e.is_valid and (v in e.verts) and len(e.link_faces) == 2
            ]
            if not candidate_edges:
                continue

            e2 = random.choice(candidate_edges)
            if not e2.is_valid:
                continue

            v1i = _subdivide_edge_midpoint_vert_index(bm, e1)
            v2i = _subdivide_edge_midpoint_vert_index(bm, e2)
            if v1i is None or v2i is None:
                continue

            bm.verts.ensure_lookup_table()
            if v1i >= len(bm.verts) or v2i >= len(bm.verts):
                continue

            v1m = bm.verts[v1i]
            v2m = bm.verts[v2i]
            if not (v1m.is_valid and v2m.is_valid):
                continue

            bmesh.ops.connect_verts(bm, verts=[v1m, v2m])
            if self.merge_midpoints:
                target_co = (v1m.co + v2m.co) * 0.5
                bmesh.ops.pointmerge(bm, verts=[v1m, v2m], merge_co=target_co)

            _cleanup_degenerate(bm, self.epsilon)
            bmesh.update_edit_mesh(context.active_object.data, loop_triangles=True, destructive=True)

        return {"FINISHED"}


class RH_OT_planarize_faces_multipass(Operator):
    bl_idname = "rh.planarize_faces_multipass"
    bl_label = "Planarize Faces (Multipass)"
    bl_options = {"REGISTER", "UNDO"}

    iterations: IntProperty(name="Iterations", default=2, min=1, max=200)

    def execute(self, context):
        if not _is_edit_mesh(context): return {"CANCELLED"}
        bm = _get_bm(context)
        faces_idx = [f.index for f in bm.faces if f.select]
        if not faces_idx: return {"CANCELLED"}

        try:
            for _ in range(self.iterations):
                bm.faces.ensure_lookup_table()
                for fi in faces_idx:
                    if fi >= len(bm.faces): continue
                    f = bm.faces[fi]
                    if not f.is_valid or len(f.verts) < 3: continue
                    p0 = sum((v.co for v in f.verts), Vector()) / len(f.verts)
                    n = f.normal.copy()
                    if n.length == 0.0: continue
                    n.normalize()
                    for v in f.verts:
                        v.co -= n * (v.co - p0).dot(n)
        finally:
            bmesh.update_edit_mesh(context.active_object.data, loop_triangles=True, destructive=True)
        return {"FINISHED"}


class RH_OT_volume_preserve_relax(Operator):
    bl_idname = "rh.volume_preserve_relax"
    bl_label = "Relax (Preserve Volume-ish)"
    bl_options = {"REGISTER", "UNDO"}

    iterations: IntProperty(name="Iterations", default=10, min=1, max=500)
    strength: FloatProperty(name="Strength", default=0.5, min=0.0, max=1.0)
    preserve_normal_component: BoolProperty(name="Preserve Normal Component", default=True)

    def execute(self, context):
        if not _is_edit_mesh(context): return {"CANCELLED"}
        bm = _get_bm(context)
        sel = [v for v in bm.verts if v.select]
        if not sel: return {"CANCELLED"}

        bm.normal_update()
        orig_data = {v: (v.co.copy(), v.normal.copy()) for v in sel if v.is_valid}

        try:
            for _ in range(self.iterations):
                targets = {}
                for v in sel:
                    if not v.is_valid: continue
                    neighbors = [e.other_vert(v) for e in v.link_edges if e.is_valid]
                    if neighbors:
                        avg = sum((nv.co for nv in neighbors), Vector()) / len(neighbors)
                        targets[v] = avg
                for v, avg in targets.items():
                    v.co = v.co.lerp(avg, self.strength)

            if self.preserve_normal_component:
                for v, (p0, n0) in orig_data.items():
                    if v.is_valid:
                        v.co -= n0 * (v.co - p0).dot(n0)
        finally:
            bmesh.update_edit_mesh(context.active_object.data, loop_triangles=True, destructive=True)
        return {"FINISHED"}


class VIEW3D_MT_rockhead(Menu):
    bl_label = "Rockhead"
    bl_idname = "VIEW3D_MT_rockhead"
    def draw(self, context):
        layout = self.layout
        layout.operator("rh.tessellate_eccentricity")
        layout.operator("rh.tessellate_random_vertex_dupe")
        layout.operator("rh.planarize_faces_multipass")
        layout.separator()
        layout.operator("rh.volume_preserve_relax")

def _draw_rockhead_in_menu(self, context):
    if _is_edit_mesh(context):
        self.layout.separator()
        icon_id = _rockhead_icon_id()
        if icon_id:
            self.layout.menu(
                "VIEW3D_MT_rockhead",
                text="Rockhead",
                icon_value=icon_id,
            )
        else:
            self.layout.menu("VIEW3D_MT_rockhead", text="🗿 Rockhead")

classes = (RH_OT_tessellate_eccentricity, RH_OT_tessellate_random_vertex_dupe, 
           RH_OT_planarize_faces_multipass, RH_OT_volume_preserve_relax, VIEW3D_MT_rockhead)

def register():
    _register_icons()
    for c in classes: bpy.utils.register_class(c)
    bpy.types.VIEW3D_MT_edit_mesh.append(_draw_rockhead_in_menu)

def unregister():
    bpy.types.VIEW3D_MT_edit_mesh.remove(_draw_rockhead_in_menu)
    for c in reversed(classes): bpy.utils.unregister_class(c)
    _unregister_icons()

if __name__ == "__main__":
    register()
    
