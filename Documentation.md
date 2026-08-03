# Dokumentáció

## Docker image build

A Dockerfile tartalmazza az összes szükséges függőséget. Fontos megjegyezni, hogy az `mmdet3d==1.1.0rc3` csomag függőségeit a Docker nem minden esetben képes automatikusan feloldani, ezért ezt a csomagot függőségek nélkül kell telepíteni, majd a szükséges dependency-ket kézzel kell hozzáadni.

A használt operációs rendszer:

- `Ubuntu 18.04.5 LTS (Bionic Beaver)`

A CUDA–Python–PyTorch verzióhármas érzékeny a kompatibilitásra, ezért ezek módosítása nem ajánlott. További fontos szempont, hogy a modell saját modulokat is használ, amelyekhez régebbi C++ fordító szükséges, de ezt az Ubuntu verzió még támogatja.

Amennyiben a Docker image alapjául szolgáló operációs rendszer megfelel a fenti verziónak, az image egy egyszerű `docker build` paranccsal elkészíthető.

Az image elkészítése előtt le kell tölteni a Github repóban található súlyokat (cspnext-s_imagenet_600e_channel-4.pth, depth_pretrained_v99_channel-4.pth, dla34-ba72cf86-base_layer_channel-4.pth) és a konkrét checkpointot (epoch_125.pth, ebből pontosan a DA3D* nevű modellnél található súlyt kell letölteni.) (https://github.com/jiayisong/DA3D). Az első három súlyfájlt a model_weight mappába kell elhelyezni, az epoch_125.pth fájlt pedig a /work_dirs/TableVI_line2 mappába.  A `worker.py` fájlban előre konfigurálható az AMQP kommunikációhoz tartozó hálózat, de ez a build után, a konténerbe belépve is módosítható. A másik opció, hogy az image elkészítése után mountoljuk fel a súlyokat.

> **Megjegyzés:** Az image buildelése jelentős időt vehet igénybe, mivel a szükséges könyvtárak mérete nagy. Az elkészült image mérete körülbelül 10 GB.

---

## Futtatás

A `worker.py` megfelelő konfigurálása után a konténer indításakor automatikusan elindul a worker folyamat. Induláskor a modell betöltődik, majd a leállításig a GPU memóriájában marad.

A worker ezután fogadja az üzeneteket, elvégzi a detekciót, majd továbbítja az eredményeket. Átlagosan egy üzenet feldolgozása körülbelül 63 ms.

### Példa indítás

```bash
docker run --rm -it --gpus all \
  --network amqp-net \
  -e AMQPURL='amqp://detector:detector123@rabbitmq:5672/%2F' \
  -e MODELDEVICE='cuda:0' \
  da3d:final
```

### Paraméterek magyarázata

- `--gpus all` – A GPU-hozzáférés engedélyezése. Ez kötelező, mert a modell csak GPU-n fut.
- `--network amqp-net` – Annak a Docker networknek a neve, amelyen a konténer fut.
- `-e AMQPURL=...` – Az AMQP kapcsolat elérési útja.
- `-e MODELDEVICE='cuda:0'` – A használt CUDA eszköz megadása.
- `da3d:final` – Az indítandó image neve.

---

## Patchek és fontos tudnivalók

A Dockerfile kiindulási alapja a publikus repository-ban található eredeti Dockerfile volt. Ennek módosításával jött létre a végleges környezet.

A projektben a test / validation / training pipeline több helyen hardcode-olva volt, ezért a verzióeltérések és az egyedi feldolgozási igények miatt néhány fájl módosítása szükségessé vált:

- `rtmdet_det3d_head.py` – Adatfeldolgozási módosítások annak érdekében, hogy a bejövő adatokat egyesével tudja kezelni.
- `single_stage_mono3d.py` – Adatfeldolgozási módosítások annak érdekében, hogy a bejövő adatokat egyesével tudja kezelni.
- `data_preprocessor.py` – Verzióeltérés miatt egy feldolgozó függvény paraméterezésének módosítása.

Ezek a módosítások nem változtatják meg a modell működését. A céljuk az volt, hogy a rendszer támogassa az alkalmazott adatstruktúrát és működési módot.

---

## `worker.py`

Ebben a fájlban található a kommunikációhoz és a feldolgozáshoz szükséges logika.

### Betöltési folyamat

- A szükséges könyvtárak importálása.
- A saját modulok regisztrálása. Ez fontos lépés, mert enélkül a modell nem működik.
- Az AMQP kommunikációhoz szükséges címek és csatornák inicializálása.
- A modell betöltése a `TableVI_line2.py` konfiguráció és az `epoch_125.pth` súlyok segítségével, GPU-ra.

### Feldolgozási folyamat

1. Beérkezik egy AMQP üzenet az előre egyeztetett formátumban.
2. Az üzenetből kinyerésre kerülnek a modell által elvárt metaadatok, például a kamera paraméterei.
3. A metaadatok konvertálása a megfelelő belső formátumra.
4. A kép dekódolása és ideiglenes mentése.
5. A dekódolt képhez létrejön egy `.pkl` fájl, amely tartalmazza a szükséges metaadatokat.
6. A modell megkapja a konfigurációt és a képet, majd lefut az inferencia.
7. A modell 3D kimenetéből kiszámításra kerülnek a 2D detekciók.
8. A detekciók és a kapcsolódó metaadatok ősszeállítása JSON formátumba.
9. A kész JSON publikálásra kerül.
10. Az ideiglenesen létrehozott `.pkl` és dekódolt `.png` fájlok törlésre kerülnek.

---

## Egyéb megjegyzések

A `worker.py` tartalmaz további segédfüggvényeket is, amelyek a bejövő képekre képesek kirajzolni a detekciókat. Ezek a jelenlegi verzióban aktívan használva vannak.
