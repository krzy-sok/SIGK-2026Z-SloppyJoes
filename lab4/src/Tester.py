import trimesh
import numpy as np
from .MeshAugmenter import decimate
from .MeshAutoencoder import MeshAutoencoder
from .ChamferDistance import chamfer_distance
from .MeshVisualizer import screenshot_mesh, draw_comparison

def compute_normal_error(mesh_orig, mesh_comp, num_samples=10000):
    # Sample strictly inside faces
    # (avoiding edges/vertices where face assignment is ambiguous)
    points, face_indices = trimesh.sample.sample_surface(mesh_orig, num_samples)
    normals_orig = mesh_orig.face_normals[face_indices]
    # Find closest points on the compressed mesh
    _, _, closest_faces = trimesh.proximity.closest_point(mesh_comp, points)
    normals_comp = mesh_comp.face_normals[closest_faces]
    # Filter out zero-length normals
    valid = ((np.linalg.norm(normals_orig, axis=1) > 1e-6) &
        (np.linalg.norm(normals_comp, axis=1) > 1e-6))  
    normals_orig = normals_orig[valid]
    normals_comp = normals_comp[valid]
    dot_products = np.sum(normals_orig * normals_comp, axis=1)
    dot_products = np.clip(dot_products, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dot_products))
    return {
        "mean_angle_deg": float(np.mean(angles_deg)),
        "max_angle_deg": float(np.max(angles_deg)),
        "rmse_angle_deg": float(np.sqrt(np.mean(angles_deg ** 2)))
    }


class MeshTestResult:
    def __init__(self, mesh_name, geo_original, geo_base, geo_model, raw_model, grid_res, decimate_ratio):
        self.raw_model = raw_model
        self.mesh_name = mesh_name
        self.geo_original = geo_original
        self.geo_base = geo_base
        self.geo_model = geo_model
        self.grid_res = grid_res
        self.decimate_ratio = decimate_ratio

        self.calculate_metrics()

    def calculate_metrics(self):
        self.RMSE_model = compute_normal_error(self.geo_original, self.geo_model)
        self.RMSE_base = compute_normal_error(self.geo_original, self.geo_base)
        self.chamfer_model = chamfer_distance(self.geo_original, self.geo_model)
        self.chamfer_base = chamfer_distance(self.geo_original, self.geo_base)

        original_bytes = self.geo_original.export(file_type="glb")
        base_bytes = self.geo_base.export(file_type="glb")
        model_bytes = self.geo_model.export(file_type="glb")

        self.compression_base = len(original_bytes)/len(base_bytes)
        self.compression_model = len(original_bytes)/len(model_bytes)
        self.compression_raw = len(original_bytes)/ len(self.raw_model)

    def to_tabulate(self):
        base_row = [f"{self.mesh_name}" ,f"decymacja ({self.decimate_ratio})", self.RMSE_base, self.chamfer_base, self.compression_base] 
        model_row = [f"{self.mesh_name}",f"model (rozdzielczość {self.grid_res})", self.RMSE_model, self.chamfer_model, self.compression_model ]
        raw_row = [f"{self.mesh_name}", f"surowa reprezentacja SDF ", "-", "-", self.compression_raw]
        return base_row, model_row, raw_row


class Tester:
    def __init__(self, model: MeshAutoencoder, device):
        self.model = model
        self.model.to(device)

    def test(self, test_loader, display =False, save_images= True, grid_res = 16, decimate_ratio = 0.1) -> list[MeshTestResult]:
        results = []
        for batch in test_loader:
            geometry_original = batch.base_mesh[0]
            model_bytes_raw = self.model.compress(batch.x, batch.edge_index, batch.batch)
            geometry_model = self.model.decompress_to_mesh(
                model_bytes_raw,
                grid_res=grid_res
            )
            geometry_base = decimate(geometry_original, decimate_ratio)

            results.append(MeshTestResult(batch.mesh_name[0], geometry_original, geometry_base, geometry_model, model_bytes_raw, grid_res, decimate_ratio))

            if save_images:
                draw_comparison([geometry_original, geometry_base, geometry_model], ["oryginalny mesh", "decymacja", "rekonstrukcja autoenkodera"], f"./output/comparison{batch.mesh_name[0]}.png")
                # screenshot_mesh(geometry_original, batch.mesh_name[0], "./output/results", batch.mesh_name[0] +"original")
                # screenshot_mesh(geometry_base, batch.mesh_name[0], "./output/results", batch.mesh_name[0] +"base")
                # screenshot_mesh(geometry_model, batch.mesh_name[0], "./output/results", batch.mesh_name[0] +"model-" + str(grid_res))


        return results
            



            
 