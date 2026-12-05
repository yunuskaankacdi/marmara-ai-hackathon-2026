# Ata - Three.js Burun Sekillendirme Entegrasyon Paketi

## Paket Icerigi
1. flame_neutral_indexed.json: 5023 vertex ve 9976 ucgen yuz (indeks sirasi %100 korunmus).
2. nose_deltas.json: 12 burun araci (6 core + 6 advanced), her arac icin indices ve deltas (metre cinsinden).
3. flame_neutral.obj: Referans ham FLAME 2023 mesh dosyasi.

## Onemli Not (OBJLoader Uyarisi)
Three.js OBJLoader varsayilan olarak yuzleri ayirip 29.928 non-indexed vertex uretir ve 0..5022 indekslerini bozar.
Bunun yerine flame_neutral_indexed.json dosyasini BufferGeometry icine dogrudan yukle:

    const geometry = new THREE.BufferGeometry();
    const basePositions = new Float32Array(meshData.vertices.flat());
    geometry.setAttribute('position', new THREE.BufferAttribute(basePositions.slice(), 3));
    geometry.setIndex(meshData.faces.flat());
    geometry.computeVertexNormals();

    function updateNoseMesh(geometry, basePositions, tools, sliderValues) {
      const pos = geometry.attributes.position.array;
      pos.set(basePositions);
      for (const tool of tools) {
        const weight = sliderValues[tool.id] || 0;
        if (weight === 0) continue;
        for (let i = 0; i < tool.indices.length; i++) {
          const vIdx = tool.indices[i] * 3;
          const d = tool.deltas[i];
          pos[vIdx]     += weight * d[0];
          pos[vIdx + 1] += weight * d[1];
          pos[vIdx + 2] += weight * d[2];
        }
      }
      geometry.attributes.position.needsUpdate = true;
      geometry.computeVertexNormals();
    }
