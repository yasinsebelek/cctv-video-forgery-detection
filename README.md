<div align="center">

# CCTV Video Forensics & Forgery Detection

**Güvenlik kamerası (CCTV) kayıtları için uçtan uca veri seti hazırlama, kontrollü sahtecilik üretimi, doğrudan FFmpeg ham-Y kanalından C++17 adli özellik çıkarımı ve sıfır veri sızıntılı (25-Fold LOCO / 5-Fold Group CV) karar motoru.**

![Python](https://img.shields.io/badge/Python-3.10+-2563eb?style=flat-square&logo=python&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-7c3aed?style=flat-square&logo=cplusplus&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-libav*%20%26%20H.264-0d9488?style=flat-square&logo=ffmpeg&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.x-d97706?style=flat-square&logo=opencv&logoColor=white)
![YOLO11n](https://img.shields.io/badge/Ultralytics-YOLO11n-dc2626?style=flat-square)
[![Dataset](https://img.shields.io/badge/Veri%20Seti-25%20Kamera%20%E2%80%A2%20321%20Video%20(Google%20Drive)-0f172a?style=flat-square&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1YA7qC44yJsDiH9MoMpWCzxBZO8Nu7PvZ?usp=share_link)

</div>

---

## 1. Sistem Mimarisi ve Veri Akışı

Proje tek yönlü, modüler ve veri sızıntısı üretmeyecek şekilde tasarlanmış **4 fazdan** oluşur. İlk iki faz (**Python**) veri setini standartlaştırır ve piksel/kare seviyesinde Ground-Truth etiketli sahte videolar üretir; son iki faz (**C++17**) ise doğrudan FFmpeg `libavformat`/`libavcodec` üzerinden sıfır dönüşümlü ham parlaklık (`Y`) kanalını, `PTS` zaman damgalarını ve `I/P/B` kare tiplerini çözerek **133 fiziksel özellik** çıkarır ve kameradan bağımsız karar motorlarını çapraz doğrulamayla kıyaslar.

![4 Fazlı Mimari ve Veri Akışı](docs/images/pipeline_architecture.png)

---

## 2. Proje Klasör Yapısı

Tüm ham videolar, hazırlanan/manipüle edilen kayıtlar, Faz 3 özellik CSV'leri ve Faz 4 değerlendirme çıktıları kök dizindeki tek **`Dataset/`** klasöründe toplanır (`Dataset/raw/` salt-okunurdur ve hiçbir zaman değiştirilmez). Kod klasörleri (`01`..`04`) yalnızca kaynak kodları, derlenmiş ikili dosyaları ve kalıcı teknik raporları barındırır.

![Klasör Yapısı](docs/images/folder_architecture.png)

---

## 3. Teknoloji Yığını

| Katman | Araç / Kütüphane | Rolü |
| :--- | :--- | :--- |
| **Faz 1 & 2 (Python)** | **FFmpeg & FFprobe** | Kare decode etmeden hızlı metadata okuma, süre kesme, kırpma ve tüm gerçek/sahte videoları birebir aynı **H.264 (CRF 18, `yuv420p`)** standardında yazma |
| **Faz 1 & 2 (Python)** | **OpenCV, NumPy, Matplotlib** | Akıllı OSD/REC kırpma, MOG2 arka plan çıkarımı, mesafe dönüşümlü bölgesel yama geçişleri, adaptif sensör gürültüsü ve görsel rapor grafikleri |
| **Faz 1 (Python)** | **Ultralytics (`YOLO11n`)** | Hareketsiz bekleyen kişi/araçları algılayarak boş arka plan aralığının gerçekten boş seçilmesini sağlama (vitrin mankeni/park halindeki araç dekor filtresi dahil) |
| **Faz 3 (C++17)** | **FFmpeg (`libavformat`, `libavcodec`, `libavutil`, `libswscale`)** | `AVFrame->data[0]` üzerinden sıfır kayıplı ham **Y kanalı**, gerçek `PTS` zaman damgaları ve `I/P/B` kare tiplerini doğrudan okuma |
| **Faz 3 & 4 (C++17)** | **CMake, OpenCV (`core`, `imgproc`, `video`), `std::thread`** | 7 adli özellik modülü (133 özellik), çok çekirdekli toplu CSV üretimi ve 4 bağımsız karar/çapraz doğrulama modülü |

---

## 4. Kurulum

### Veri Seti İndirme (Google Drive)

Büyük video dosyaları nedeniyle `Dataset/` klasörü Git deposuna dahil edilmemiştir. Tüm veri setine (ham kayıtlar, hazırlanan/manipüle edilen videolar ve özellik CSV'leri) aşağıdaki bağlantıdan ulaşabilir ve indirip proje kök dizinindeki **`Dataset/`** klasörüne yerleştirebilirsin:

> **Veri Seti (Google Drive):** [CCTV Video Forensics Dataset (25 Kamera • 321 Video)](https://drive.google.com/drive/folders/1YA7qC44yJsDiH9MoMpWCzxBZO8Nu7PvZ?usp=share_link)

### Sistem Bağımlılıkları (macOS / Homebrew)

```bash
brew install ffmpeg cmake pkg-config opencv
```

### Python Sanal Ortamı (Faz 1 & Faz 2)

```bash
cd CCTV-PROJECT
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### C++17 Derleme (Faz 3 & Faz 4)

```bash
# Faz 3 — C++17 Adli Özellik Çıkarım Motoru
cmake -S 03-Forgery-Detection -B 03-Forgery-Detection/build
cmake --build 03-Forgery-Detection/build -j4

# Faz 4 — 4 Bağımsız Karar ve Çapraz Doğrulama Modülünü Derle ve Çalıştır
./04-Decision-Engine/run_all.sh
```

> **Not:** Sanal ortamı aktif etmeden tek komut çalıştırmak istersen aşağıdaki Python komutlarında `python` yerine `.venv/bin/python` yazabilirsin.

---

## 5. Faz 1 — Video Hazırlama (`01-Video-Preparation`)

Ham CCTV kayıtlarını (`Dataset/raw/`) bayt düzeyinde değiştirmeden (**SHA-256 korumalı**) standart, temiz ve manipülasyona hazır hale getirir.

![Faz 1 Çalışma Akışı](docs/images/phase1_workflow.png)

### Nasıl Çalışır? (10 Aşamalı Akış)

1. **Okunabilirlik ve SHA-256 Parmak İzi:** Ham dosyanın SHA-256 özeti alınır ve `FFprobe` ile akışın bozuk olmadığı doğrulanır. Açılamayan dosyalar `Dataset/rejected/` klasörüne ayrılır.
2. **Metadata ve Çözünürlük Kontrolü:** FPS, süre ve kodek bilgileri çıkarılır. `30 sn` altı veya `512×512` altı kayıtlar elenir; yapay kalite bozulmasını önlemek için **upscaling yapılmaz**.
3. **Analiz Öncesi Kırpma Planı (OSD / `REC`):** Siyah kenar şeritleri, tarih-saat sayaçları, kamera isimleri ve köşedeki yanıp sönen kırmızı kayıt ışığı daha hareket analizine geçmeden önce tespit edilerek temiz çalışma alanı (**ROI**) belirlenir. Böylece saat sayacındaki saniye değişimleri hareket sanılmaz.
4. **Hibrit Hareket ve Boşluk Analizi:** Planlanan temiz ROI içinde **Kare Farkı + MOG2 arka plan çıkarımı (gölgeler dahil) + yerel `YOLO11n` nesne tespiti + ani ışık değişimi filtresi** birlikte koşar. Hareket etmeden sahnede bekleyen kişi/araçlar da `YOLO11n` ile yakalanır (vitrin mankeni/park halindeki sabit dekorlar filtrelenir).
5. **Süre Eşitleme (`30–60 sn`):** `30–60 sn` arası kayıtlar olduğu gibi korunur; `60 sn` üzeri kayıtlardan en dengeli **60 sn** kesit seçilir. En az **`3 sn` kesintisiz durağan/boş aralık** zorunludur; sahnede hiç hareket bulunmayan tamamen boş kamera kayıtları da kabul edilir.
6. **FFmpeg Uzamsal Kırpma ve Kodlama:** Seçilen kesite planlanan kırpma kutusu uygulanır, video standart **H.264 (`CRF 18`, `yuv420p`)** formatına kodlanır ve kontrol için `crop_preview.png` üretilir.
7. **Son Hareket Doğrulaması:** Video süresi 5. adımda kesildiyse yeni `60 sn` klip yeniden analiz edilir; süre değişmediyse 4. adımda ROI üzerinde yapılan analiz tekrar kullanılarak zaman kazanılır.
8. **Boş Arka Plan ve Hareket Grafiği:** En uzun boş/durağan aralığın tam ortasından referans `background.png` karesi alınır ve hareket/durağanlık zaman çizelgesi (`motion_graph.png`) çizilir.
9. **Son Uyum ve Değişmezlik Doğrulaması:** Çıktı videosunun tüm standartları sağladığı ve `Dataset/raw/` içindeki orijinal dosyanın **SHA-256** değerinin değişmediği doğrulanır.
10. **Paketleme ve Raporlama:** Temiz video `videos/authentic/`, analiz JSON'u ve görseller `metadata/preparation/` altına kaydedilir.

### Örnek Faz 1 Çıktısı (Hareket / Durağanlık Zaman Grafiği)

![Faz 1 Örnek Hareket Grafiği](docs/images/sample_phase1_motion.png)

### Faz 1 Komutları

```bash
# Dataset/raw/ içindeki tüm videoları hazırla (bitmişleri otomatik atlar)
python 01-Video-Preparation/main.py

# Sadece seçili video(ları) hazırla (uzantı yazmasan da olur)
python 01-Video-Preparation/main.py video-1 video-12

# Zorla yeniden işle veya manuel kırpma uygula
python 01-Video-Preparation/main.py video-1 --force
python 01-Video-Preparation/main.py video-1 --crop 0,24,720,552
python 01-Video-Preparation/main.py video-1 --crop none
```

### Faz 1 Çıktı Konumları (`Dataset/output/<video_adi>/`)

| Yol | Açıklama |
| :--- | :--- |
| `videos/authentic/<video_adi>.mp4` | Kırpılmış, `30–60 sn` normalize edilmiş temiz H.264 (CRF 18) gerçek video |
| `metadata/preparation/<video_adi>_analysis.json` | Metadata, kırpma kutusu, hareket/durağanlık aralıkları ve SHA-256 doğrulama raporu |
| `metadata/preparation/<video_adi>_background.png` | En uzun durağan aralığın ortasından alınan boş arka plan referans karesi |
| `metadata/preparation/<video_adi>_motion_graph.png` | Hareketli ve durağan aralıkları gösteren zaman grafiği |
| `metadata/preparation/<video_adi>_crop_preview.png` | Kırpma kutusunu ve piksel cetvelini gösteren görsel kontrol çıktısı |

---

## 6. Faz 2 — Kontrollü Video Manipülasyonu (`02-Video-Manipulation`)

`Dataset/output/<video_adi>/` altındaki Faz 1 çıktılarını (`authentic/*.mp4`, `analysis.json`, `background.png`) kullanarak gerçekçi CCTV saldırı senaryolarını temsil eden **3 ana yöntem × 4 varyasyon = kamera başına 12 sahte video** üretir.

![Faz 2 Çalışma Akışı](docs/images/phase2_workflow.png)

### Nasıl Çalışır?

- **Otomatik Hedef ve Sensör Profili Hazırlığı:** `analysis.json` içindeki en uzun durağan aralık, hareketli aralıklar ve `background.png` okunur. `noisy` varyasyonlar için kameranın kendi durağan ardışık karelerinden gerçek **sensör gürültü şiddeti (`σ`)** otomatik ölçülür (isteğe bağlı `--noise` ile elle verilebilir).
- **1. Durağan Video Döngüsü (`loop`):** En uzun durağan aralıktan uç güvenlik payı bırakılarak `3–5 sn` uzunluğunda temiz bir kesit seçilir. `forward` modunda `[0..K-1]` doğrudan tekrarlanır; `pingpong` modunda `[0..K-1, K-2..1]` şeklinde ileri-geri akarak uç karelerin çiftlenmesi engellenir. `full` tüm videoyu, `partial` ise seçilen hareketli olayı örter.
- **2. Tek Kare Dondurma (`freeze`):** Boş arka plan karesi tüm video (`full`) veya hedef zaman aralığı (`partial`) boyunca sabitlenir. `pure` modda birebir aynı kare yazılır (`0` fark); `noisy` modda donukluğu gizlemek için her kareye kameranın ölçtüğü `σ` değerinde bağımsız Gauss sensör gürültüsü eklenir.
- **3. Bölgesel Dondurma (`region`):** Yalnızca hareketin yoğunlaştığı sahne bölgesi dondurulur, sahnenin geri kalanı normal akmaya devam eder. Hedef dikdörtgen (**ROI**) hareket ısı haritasından otomatik bulunur (veya `--roi` ile verilir); yama kenarlarında keskin sınır izi kalmaması için **mesafe dönüşümlü yumuşak harmanlama** ve **yerel parlaklık/ışık eşitleme** uygulanır, ek olarak piksel bazlı binary maske (`255` = sahte bölge, `0` = gerçek sahne) üretilir.
- **O(1) Bellek Akışı ve Adil Kodlama:** Kareler RAM'de biriktirilmeden tek tek üretilip `FFmpeg` borusuna aktarılır ve orijinal gerçek videoyla birebir aynı **FPS, çözünürlük ve H.264 (`CRF 18`, `yuv420p`)** profilinde kaydedilir. Böylece Faz 3/4 tespit algoritması kodek farkını değil, gerçek fiziksel manipülasyon izlerini ölçer.

| Yöntem | Kısa Ad | Varyasyonlar (4 Adet) | Öne Çıkan Özellik |
| :--- | :---: | :--- | :--- |
| **1. Durağan Video Döngüsü** | `loop` | `full_forward`, `full_pingpong`, `partial_forward`, `partial_pingpong` | En uzun durağan aralıktan `3–5 sn` kesit; ping-pong uçlarında kare çiftlenmez |
| **2. Tek Kare Dondurma** | `freeze` | `full_pure`, `full_noisy`, `partial_pure`, `partial_noisy` | `noisy` modda kameranın kendi durağan karelerinden ölçülen adaptif sensör gürültüsü |
| **3. Bölgesel Dondurma** | `region` | `full_pure`, `full_noisy`, `partial_pure`, `partial_noisy` | Hareket ısı haritasıyla otomatik ROI, mesafe dönüşümlü yumuşak kenar, ışık eşitleme + piksel maskesi |

### Örnek Faz 2 Çıktısı (Bölgesel Dondurma ve İkili Ground-Truth Maskesi)

![Faz 2 Örnek Bölgesel Dondurma Önizlemesi](docs/images/sample_phase2_region.png)

### Faz 2 Komutları

```bash
# Tüm hazır videolar için 3 yöntemi de üret (bitmişleri otomatik atlar)
python 02-Video-Manipulation/main.py

# Sadece seçili video(lar) için 3 yöntemi de üret
python 02-Video-Manipulation/main.py video-1 video-12

# Tek yöntem, varyasyon, manuel ROI / aralık / gürültü seçenekleri
python 02-Video-Manipulation/main.py video-1 --method loop
python 02-Video-Manipulation/main.py video-1 --method freeze --variant full_pure partial_noisy --noise 2.5
python 02-Video-Manipulation/main.py video-1 --method region --roi 200,140,180,220
python 02-Video-Manipulation/main.py video-16 --method freeze --start 15 --end 30 --force
```

### Faz 2 Çıktı Konumları (`Dataset/output/<video_adi>/`)

| Yol | Açıklama |
| :--- | :--- |
| `videos/<yontem>/*_<varyasyon>.mp4` | Üretilen sahte CCTV videoları (yalnızca `.mp4`) |
| `metadata/<yontem>/*_gt.json` | Kare bazlı manipülasyon aralıkları, RLE etiketleri, kaynak kare/kesit, gürültü profili ve ROI |
| `metadata/<yontem>/*_<yontem>_timeline.png` | 4 varyasyonun orijinal ve manipüle edilen saniyelerini gösteren özet zaman çizelgesi |
| `metadata/region_freezing/*_region_mask.png` | Piksel seviyesi Ground-Truth binary maske (`255` = manipüle bölge, `0` = gerçek sahne) |
| `metadata/region_freezing/*_region_preview.png` | Orijinal + ROI kutusu, bölgesel dondurma sonucu ve binary maskenin 3 panelli karşılaştırması |

---

## 7. Faz 3 — C++17 Adli Özellik Çıkarım Motoru (`03-Forgery-Detection`)

Yüksek hızlı ve sıfır dönüşümlü **C++17 + FFmpeg (`libav*`)** tabanlı özellik çıkarım motorudur. Her videodan **7 bağımsız modülde 133 fiziksel ve istatistiksel özellik** (9 meta sütunla birlikte toplam **142 CSV sütunu**) çıkarır.

> **Detaylı Teknik Doküman:** [Video_Forgery_Detection_Teknik_Dokuman.pdf](03-Forgery-Detection/docs/Video_Forgery_Detection_Teknik_Dokuman.pdf) | [teknik_dokuman.html](03-Forgery-Detection/docs/teknik_dokuman.html)

![Faz 3 Çalışma Akışı](docs/images/phase3_workflow.png)

### Nasıl Çalışır?

1. **Veri Seti Tarama ve Paralel İşçi Havuzu:** `DatasetScanner`, `config/dataset.cfg` (`../Dataset/output`) altındaki tüm kameraları (veya `--group` ile tek kamerayı) keşfeder. `AnalysisPipeline::analyzeBatch` içinde `std::thread` işçi havuzu videoları paralel işlerken OpenCV/FFmpeg iç thread sayısını `1`'e sabitleyerek çekirdek yarışını (oversubscription) engeller.
2. **Sıfır Kayıplı Doğrudan FFmpeg Çözücü (`VideoLoader`):** H.264/H.265 videolar dosya içinde zaten `YUV420p` saklanır. OpenCV'nin `YUV → BGR → Gray` gereksiz dönüşüm ve yuvarlama kaybını atlayarak doğrudan `AVFrame->data[0]` **ham parlaklık (Y) matrisi**, gerçek **`PTS` zaman damgaları** (eksik / monoton olmayan kontrolü dahil) ve **`I / P / B` kare tipleri** çözülür.
3. **Tek Geçişli Akış (`Packet 0 → N`):** Videonun tamamı belleğe yüklenmez. Çözülen her `FramePacket` anında 7 adli modülün `processFrame()` fonksiyonundan geçer; video bittiğinde `finalize()` çağrılarak 133 sayısal metrik toplanır.
4. **Çift Katmanlı CSV Çıktısı (`CsvWriter`):** Her kamera grubunun sonucu kendi `Dataset/features/cameras/<video_adi>.csv` dosyasına yazılır ve hemen ardından tüm kamera CSV'leri doğal sayısal sırayla (`video-1`, `video-2`, ..., `video-25`) tek **`Dataset/features/all_features.csv`** dosyasında otomatik birleştirilir.

### 7 Adli Özellik Modülü (133 Özellik)

| # | Modül | Önek | Özellik Sayısı | Ne Ölçer? |
| :-: | :--- | :---: | :-: | :--- |
| **1** | **Frame Similarity** | `fs_*` | 30 | MAE, MSE, PSNR, SSIM, NCC istatistikleri, birebir/yakın kopya oranı, ileri ve ping-pong dinamik döngü uzunlukları |
| **2** | **Temporal Analysis** | `ta_*` | 22 | 1. ve 2. derece zamansal türevler, histogram L1, parlaklık farkı, I-frame fark oranı, `PTS` aralık sapması ve tekdüzelik |
| **3** | **Motion Analysis** | `ma_*` | 19 | Optik akış hızı, tepe/aktif oran, yön tutarlılığı (`coherence`), ani akış sıçramaları, otokorelasyon ve sıfır-hareket oranı |
| **4** | **Static Interval** | `si_*` | 18 | Kesin (`strict`) ve yapısal (`struct`) durağanlık süreleri, gürültü baskılama ve bölgesel durağanlık kontrastı |
| **5** | **Variogram Analysis** | `va_*` | 13 | Çoklu gecikmeli zamansal (`lag 1/2/4/8`, büyüme oranı, nugget, log-eğim) ve uzamsal (`h1/h2/h4`) variogram profili |
| **6** | **Residual Analysis** | `ra_*` | 17 | Yüksek-frekans kalıntı enerjisi, CV, basıklık (kurtosis), adım sıçramaları ve ardışık kalıntı korelasyonu |
| **7** | **Camera Noise (PRNU)** | `cn_*` | 14 | Sensör gürültüsü standart sapması, ardışık gürültü korelasyonu, PRNU korelasyonu, uzamsal blok CV ve PRNU kalıcılığı |

### Faz 3 Komutları

Varsayılan modda (özel `--out` verilmediğinde) her kamera grubunun kendi CSV'si **`Dataset/features/cameras/<video_adi>.csv`** altına yazılır ve tüm kameralar otomatik olarak tek birleşik **`Dataset/features/all_features.csv`** dosyasında toplanır:

```bash
cd 03-Forgery-Detection

# 1) Tüm veri setini işle -> her kamera CSV'si + birleşik all_features.csv
./bin/forgery_detector --split all --threads 4

# 2) Yeni eklenen tek bir kamera grubunu (örn. video-26) işle ve all_features.csv'yi otomatik güncelle
./bin/forgery_detector --group video-26 --threads 4

# 3) Mevcut tüm kamera CSV'lerini yeniden decode etmeden anında all_features.csv'de birleştir
./bin/forgery_detector --merge-only

# 4) Tek bir videonun 133 özelliğini özel bir CSV dosyasına çıkar
./bin/forgery_detector ../Dataset/output/video-1/videos/authentic/video-1.mp4 --out ../Dataset/features/single_test.csv
```

### Faz 3 Çıktı Konumları (`Dataset/features/`)

| Yol | Açıklama |
| :--- | :--- |
| `Dataset/features/cameras/<video_adi>.csv` | Her kameranın gerçek + manipüle videolarına ait kendi 142 sütunlu özellik CSV'si (25 kamera) |
| `Dataset/features/all_features.csv` | Tüm kameraların doğal sayısal sırayla birleştirilmiş tek ana özellik tablosu (321 satır) |

---

## 8. Faz 4 — C++17 Karar Motoru ve Çapraz Doğrulama (`04-Decision-Engine`)

Doğrudan **`Dataset/features/cameras/`** altındaki tek kaynak CSV'leri okuyarak **25 kamera / 321 video** (`25` gerçek + `296` manipüle) üzerinde **sıfır veri sızıntısı (kamera bazlı ayrım)** ilkesiyle 4 aşamalı bilimsel değerlendirme yapar ve tüm sonuç tablolarını **`Dataset/evaluation/`** altına yazar.

> **Kapsamlı Değerlendirme Raporu:** [04_Decision_Engine_Kapsamli_Rapor.pdf](04-Decision-Engine/docs/04_Decision_Engine_Kapsamli_Rapor.pdf) | [rapor_kapsamli.html](04-Decision-Engine/docs/rapor_kapsamli.html)

![Faz 4 Çalışma Akışı](docs/images/phase4_workflow.png)

### Nasıl Çalışır?

1. **Sıfır Veri Sızıntılı Kamera Ayrımı:** Videolar rastgele değil, **kamera grubu bazında** ayrılır; yani bir kameranın gerçek ve sahte kayıtları hiçbir zaman eğitim ile test setleri arasına bölünmez. Model her test kamerasını ilk kez görür.
2. **Yalnızca Gerçek Videolardan Adaptif Eşik Öğrenimi (`fit`):** Eğitim kameralarındaki **yalnızca gerçek (authentic)** videoların uç istatistiklerinden 8 fiziksel dalın karar sınırları otomatik hesaplanır. Eğitim kamera sayısı azken aşırı öğrenmeyi önlemek için güvenlik marjı `scale = max(1.0, √(20 / N_auth))` formülüyle genişler; kamera sayısı arttıkça eşikler kendiliğinden daralıp kararlı hale gelir.
3. **Yorumlanabilir 8 Dallı Fiziksel Karar Ağacı (`predict`):** Test videosu 8 bağımsız fiziksel kuraldan geçer — kare benzerliği (`D1: fs_ncc_mean`, `D2: fs_near_dup_ratio`), optik akış yön tutarlılığı (`D3: ma_coherence_std`, `D4: ma_coherence_mean`), zamansal variogram (`D5: va_temp_lag1_mean`), donma süreleri (`D6: si_longest_strict_sec`, `D7: si_longest_struct_ratio`) ve sensör gürültüsü tutarlılığı (`D8: cn_consec_corr_std`). Herhangi 1 dal ihlal edilirse video **SAHTE** işaretlenir, tetiklenen tüm dallar eşik değerleriyle birlikte açıkça raporlanır ve güven skoru `tetiklenen_dal / 8` olarak hesaplanır.
4. **4 Kademeli Bilimsel Kıyaslama:** Sabit eşikli `01_baseline_rule_tree` (overfitting göstergesi), büyüyen eğitim setli `02_adaptive_rule_tree` (`7k → 13k` öğrenme eğrisi), her kameranın tek tek kör bırakıldığı **`03_loco_25fold_cv`** ve 5 eşit kamera grubuna bölünen **`04_group_5fold_cv`** arka arkaya çalıştırılıp `Dataset/evaluation/` altında özetlenir.

### Gerçek Değerlendirme Sonuçları (25 Kamera • 321 Video)

![Faz 4 Değerlendirme Sonuçları](docs/images/benchmark_dashboard.png)

### Gerçek 321-Video Değerlendirme Tablosu (`Dataset/evaluation/benchmark_summary.csv`)

| Modül | Değerlendirme Protokolü | Video | Özgüllük (Gerçek) | Yakalama (Sahte) | Dengeli Doğruluk | Kesinlik (Precision) | F1 Skoru | FF / TL / RF Recall |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`01_baseline_rule_tree`** | 7k Sabit → 18k Kör Test | 230 | %16.67 | %94.34 | %55.50 | %93.02 | %93.68 | %97.2 / %94.1 / %91.7 |
| **`02_adaptive_rule_tree`** | 7k Adaptif → 18k Kör Test | 230 | %77.78 | %82.08 | %79.93 | %97.75 | %89.23 | %94.4 / %88.2 / %63.9 |
| **`02_adaptive_rule_tree`** | 13k Adaptif → 12k Kör Test | 156 | **%100.00** | **%84.03** | **%92.01** | **%100.00** | **%91.32** | %95.8 / %91.7 / %64.6 |
| **`03_loco_25fold_cv`** | **25-Fold LOCO (Her Kamera Tek Tek Kör)** | 321 | **%92.00** *(23/25)* | %70.61 | **%81.30** | **%99.05** | %82.45 | %92.0 / %79.2 / %41.0 |
| **`04_group_5fold_cv`** | **5-Fold Grup CV (20 Eğitim / 5 Kör Test)** | 321 | **%88.00** *(22/25)* | %73.65 | **%80.82** | **%98.64** | **%84.33** | %94.0 / %81.3 / %46.0 |

### Faz 4 Komutları

```bash
# 4 bağımsız C++17 modülünü tek komutla derle, çalıştır ve özet tabloları üret
./04-Decision-Engine/run_all.sh
```

---

## 9. Güvenli Temizlik Aracı (`clean_outputs.py`)

`Dataset/raw/`, `.venv/`, `models/yolo11n.pt`, kalıcı PDF/HTML teknik raporlar (`03-Forgery-Detection/docs/`, `04-Decision-Engine/docs/`) ve tüm kaynak kodlara **kesinlikle dokunmadan**, yalnızca üretilen veri/CSV çıktılarını (`Dataset/output/`, `Dataset/rejected/`, `Dataset/features/`, `Dataset/evaluation/`) ve derleme/Python önbelleklerini temizler:

```bash
# Silmeden önce nelerin temizleneceğini ve kazanılacak alanı önizle
python clean_outputs.py --dry-run

# Sadece belirli bir fazı temizle (1, 2, 3 veya 4)
python clean_outputs.py --phase 3 --dry-run
python clean_outputs.py --phase 4

# Tüm faz çıktılarını ve önbellekleri temizle
python clean_outputs.py
```
