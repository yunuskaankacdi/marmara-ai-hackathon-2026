# Katan — Fotoğraftan 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu (5–6 Aralık 2026) kapsamında **Katan** ekibi (**Yunus Kaan Kaçdı, Ata Baki Sütlü, Mehmethan Duysak, Ertuğrul Yücebudak**) tarafından geliştirilen, telefonla çekilmiş fotoğraflardan (ve isteğe bağlı kısa videodan) kişiye özgü dokulu 3D kafa üreten ve milimetrik burun estetiği simülasyonu sunan web uygulaması.

---

## Mimari Akış

1. **Medya Kalite & Poz Kontrolü (`backend/qc.py`)**
   - `MediaPipe FaceLandmarker` (478 3D yüz noktası) ve OpenCV ile bulanıklık, parlaklık, kadraj ve baş açısı (`0°`, `±45°`, `±90°`) doğrulaması yapılır.
   - İsteğe bağlı 5–10 sn'lik videodan bulanıklık ve yaw açısı çeşitliliğine göre en net ek kareler otomatik seçilir.
2. **Çok Açılı 3D Geometri & Kamera Pozu (`VGGT-1B-Commercial`)**
   - Tüm açılardan gelen kareler `bfloat16` (`torch.amp.autocast`) altında lokal GPU üzerinde tek ileri beslemede işlenerek kamera matrisleri ve yoğun 3D nokta bulutu çıkarılır.
3. **Kişiye Özgü Sabit Topolojili Kafa (`FLAME 2023 Open` + İki Aşamalı Fitting)**
   - VGGT nokta bulutu Umeyama dönüşümüyle FLAME metre koordinatlarına hizalanır.
   - Aşama 1: Global FLAME şekil ($\beta$) parametreleri optimize edilir.
   - Aşama 2: Burun kemeri, ucu, kanatları ve yüz yüzeyi Laplacian düzgünlük kısıtıyla kişiye özgü olarak ince ayarlanır (ortalama burun şablonuna düşülmez).
4. **Çok Açılı HD Ten Dokusu & Prosedürel RBF (`2048x2048` Multi-View + 4-Bantlı Laplacian)**
   - Orijinal yüksek çözünürlüklü fotoğraflar yüzey normali görünürlük ağırlığı, `7x7` Z-buffer örtüşme kontrolü, Prosedürel RBF uzamsal yumuşatma ve 4-bantlı Laplacian piramit harmanlamasıyla `2048x2048` UV haritasına aktarılır.
   - Bağımsız saç kabuğu (`KatanHair`) ve boyun tabanı (`NeckCap`) düğümleriyle 5023 yüz topolojisi bozulmadan temiz 3D sunum sağlanır.
5. **3D Stüdyo & Milimetrik Araçlar (`frontend/` — Three.js + React)**
   - `6 temel` + `6 ek` burun aracı (`mm`, `derece`, `%`), araca göre otomatik kamera açısı geçişi, **Dudak / Perialar gerginlik paneli**, `6 standart görünüm`, `Yan Yana` ve `Perde` karşılaştırma, canlı anatomik ölçüm çizgileri, `mm` fark ısı haritası, `GLB + JSON` dışa aktarma ve `6 görünüm PNG / PDF Pafta`.

---

## Kullanılan Modeller ve Lisans Beyanı

| Bileşen / Model | Kullanım Amacı | Lisans | Ticari Kullanım Notu |
| :--- | :--- | :--- | :--- |
| **MediaPipe Face Landmarker** | Yüz noktaları (478) & poz/kalite kontrolü | Apache 2.0 | Ticari kullanıma açık |
| **VGGT-1B-Commercial** (`facebook/VGGT-1B-Commercial`) | Çoklu görüntüden 3D nokta bulutu & kamera pozları | VGGT Acceptable Use Policy (`vggt-aup-license`) | Ticari kullanıma izinli (askeri kullanım hariç) |
| **FLAME 2023 Open** | Sabit topolojili 3D kafa şablonu (5023 vertex) | CC-BY-4.0 | Ticari kullanıma açık *(hazır non-commercial FLAME dokusu kullanılmamıştır)* |
| **Three.js / React / FastAPI** | 3D web görüntüleme ve API servisi | MIT | Ticari kullanıma açık |

---

## Kullanılan Donanım

- **CPU:** AMD Ryzen 7
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA + `bfloat16`)
- **İşletim Sistemi:** Windows 11 (yerel çalışma; yüz fotoğrafları internete yüklenmez ve işlem sonrası ham yüklemeler otomatik silinir).

---

## Kurulum ve Çalıştırma

### 1. Model Dosyalarını Hazırlama (`.gitignore` kapsamındadır)
- `assets/flame/flame2023_Open.pkl`: [FLAME 2023 Open](https://flame.is.tue.mpg.de/) (`CC-BY-4.0`)
- `assets/mediapipe/face_landmarker.task`: MediaPipe FaceLandmarker float16 task dosyası
- `assets/vggt_repo/`: `https://github.com/facebookresearch/vggt.git`
- `assets/vggt_model/`: `facebook/VGGT-1B-Commercial` (`config.json` + `model.safetensors`)

### 2. Backend (FastAPI)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 3. Frontend (Vite + Three.js)
```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
