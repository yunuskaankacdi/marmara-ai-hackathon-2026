# Frontend ↔ FastAPI Kontratı (Katan Ekibi)

Frontend (`frontend/`) Vite proxy üzerinden `/api` adresine (varsayılan `http://127.0.0.1:8000`, arayüzdeki "Sunucu Ayarı" ile LAN IP'si de girilebilir) istek atar.

## 1. Sağlık Kontrolü
`GET /api/health` → `200 OK` (`{"status": "ok"}`)

## 2. Opsiyonel Ön Kalite & Poz Kontrolü
`POST /api/validate-media` (`multipart/form-data`)
- Alanlar: `front`, `oblique_right`, `oblique_left`, opsiyonel `profile_right`, `profile_left`, `video`
- Yanıt:
```json
{
  "valid": false,
  "issues": [
    {
      "slot": "oblique_right",
      "level": "error",
      "message_tr": "Sağ çapraz fotoğrafta yüz açısı yetersiz. Lütfen başınızı yaklaşık 45° sağa çevirin."
    }
  ]
}
```

## 3. 3D Kafa & Doku Üretimi
`POST /api/reconstruct` (`multipart/form-data`)
- Alanlar: `front`, `oblique_right`, `oblique_left`, opsiyonel `profile_right`, `profile_left`, `video`
- Yanıt (`200 OK`):
```json
{
  "job_id": "person1-001",
  "model_url": "/api/jobs/person1-001/head_original.glb",
  "unit_scale_mm": 1000.0,
  "head_center": [0, 0, 0],
  "landmarks_3d": {
    "glabella": [0.0, 0.028, 0.095],
    "sellion": [0.0, 0.016, 0.091],
    "rhinion": [0.0, 0.003, 0.104],
    "pronasale": [0.0, -0.014, 0.116],
    "subnasale": [0.0, -0.023, 0.098],
    "upper_lip": [0.0, -0.036, 0.097],
    "alar_left": [0.017, -0.016, 0.097],
    "alar_right": [-0.017, -0.016, 0.097],
    "columella": [0.0, -0.019, 0.106]
  },
  "morph_targets_url": "/api/jobs/person1-001/nose_morphs.json",
  "timings_ms": {
    "validation": 350,
    "geometry": 15200,
    "texture": 3800,
    "total": 19350
  },
  "video_frames_used": 4
}
```

### Önemli Notlar (Backend Ekibi İçin)
1. **Koordinat Ekseni:** `.glb` modeli düz karşıya (`+Z`), kafa dik (`+Y` yukarı, `+X` kişinin solu) hizalı olmalı.
2. **Ölçek (`unit_scale_mm`):** 1 model biriminin kaç milimetre olduğu (`1000.0` metre için, `1.0` milimetre için).
3. **Morph Targets (İsteğe Bağlı):** `morph_targets_url` (veya inline `morph_targets`) gönderilmezse bile frontend `landmarks_3d` (veya otomatik burun tespiti) üzerinden 12 aracın tamamını 60 FPS RBF/Gaussian deformasyonla çalıştırır. Mehmet spesifik FLAME vertex maske vektörleri üretirse şu araç ID'leriyle gönderebilir:
   `dorsal_hump`, `tip_projection`, `tip_rotation`, `tip_width`, `alar_base_width`, `dorsum_width`, `radix_height`, `nose_length`, `columella_show`, `nostril_flare`, `deviation_correction`, `supratip_break`.
