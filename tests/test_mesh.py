import numpy as np
import trimesh

mesh = trimesh.load("data/flame_neutral.obj", process=False)
verts = np.asarray(mesh.vertices)  # (5023, 3) metre cinsinden
faces = np.asarray(mesh.faces)     # (9976, 3)

assert verts.shape == (5023, 3), f"Beklenen 5023 vertex, gelen: {verts.shape}"
assert faces.shape == (9976, 3), f"Beklenen 9976 face, gelen: {faces.shape}"

# Burun ucu (pronasale) adayi: orta hatta en ondeki (+Z) nokta
midline = np.abs(verts[:, 0]) < 0.010
nose_idx = np.where(midline)[0][np.argmax(verts[midline, 2])]
print("Boyutlar (mm):", np.ptp(verts, axis=0) * 1000)
print("Pronasale aday idx:", nose_idx, "coord (m):", verts[nose_idx])