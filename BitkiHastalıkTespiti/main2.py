import cv2
import numpy as np
import tkinter as tk

from tkinter import filedialog, messagebox
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageTk, ImageOps

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.drawing.image import Image as ExcelImage


# =====================================================
# 1. GENEL AYARLAR
# =====================================================

ROOT = Path(__file__).resolve().parent
SONUCLAR = ROOT / "Sonuclar"
SONUCLAR.mkdir(exist_ok=True)

YESIL = "#174D3B"
ACIK_YESIL = "#E8F3EC"
ARKA_PLAN = "#F1F5F9"
KIRMIZI = "#B91C1C"
BEYAZ = "#FFFFFF"


# =====================================================
# 2. GÖRÜNTÜ OKUMA VE KAYDETME
# =====================================================

def resim_oku(yol):

    veri = np.fromfile(str(yol), dtype=np.uint8)

    resim = cv2.imdecode(
        veri,
        cv2.IMREAD_COLOR
    )

    if resim is None:
        raise ValueError("Görüntü okunamadı.")

    return resim


def resim_kaydet(yol, resim):

    basarili, veri = cv2.imencode(".png", resim)

    if not basarili:
        raise ValueError("Görüntü kaydedilemedi.")

    veri.tofile(str(yol))


def kernel(boyut):

    boyut = max(1, int(boyut))
    boyut = boyut | 1

    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (boyut, boyut)
    )


def maske_olustur(kosul):

    return kosul.astype(np.uint8) * 255


# =====================================================
# 3. GÜRÜLTÜ TEMİZLEME
# =====================================================

def gurultu_temizle(maske, minimum_alan):

    adet, etiketler, istatistikler, _ = (
        cv2.connectedComponentsWithStats(
            maske,
            connectivity=8
        )
    )

    temiz = np.zeros_like(maske)

    for i in range(1, adet):

        alan = istatistikler[i, cv2.CC_STAT_AREA]

        if alan >= minimum_alan:
            temiz[etiketler == i] = 255

    return temiz


def en_buyuk_bolge(maske):

    adet, etiketler, istatistikler, _ = (
        cv2.connectedComponentsWithStats(
            maske,
            connectivity=8
        )
    )

    if adet <= 1:
        raise ValueError("Yaprak tespit edilemedi.")

    en_buyuk = 1 + np.argmax(
        istatistikler[1:, cv2.CC_STAT_AREA]
    )

    return maske_olustur(
        etiketler == en_buyuk
    )


# =====================================================
# 4. YAPRAK SAPINI TEMİZLEME
# =====================================================

def sap_temizle(yaprak_maskesi):

    _, _, w, h = cv2.boundingRect(yaprak_maskesi)

    boyut = min(w, h)

    orijinal_alan = cv2.countNonZero(
        yaprak_maskesi
    )

    sonuc = yaprak_maskesi.copy()

    # Farklı boyutlarda morfolojik açma uygulanır.
    for oran in [0.025, 0.035, 0.045, 0.055]:

        k = max(3, int(boyut * oran))
        k = min(k, 101)

        aday = cv2.morphologyEx(
            yaprak_maskesi,
            cv2.MORPH_OPEN,
            kernel(k)
        )

        if cv2.countNonZero(aday) == 0:
            continue

        aday = en_buyuk_bolge(aday)

        yeni_alan = cv2.countNonZero(aday)

        # Yaprağın büyük bölümünün yanlışlıkla
        # silinmesini önle.
        if yeni_alan >= orijinal_alan * 0.95:

            sonuc = aday

    return sonuc


# =====================================================
# 5. ARKA PLAN AYRIŞTIRMA
# =====================================================

def yaprak_tespit(resim, secili_alan=None):

    h, w = resim.shape[:2]

    if min(h, w) < 20:
        raise ValueError("Görüntü çok küçük.")

    # Görüntünün kenarlarına ek boşluk eklenir.
    # Böylece kenara yakın yapraklar kesilmez.
    bosluk = max(5, int(min(h, w) * 0.02))

    genisletilmis = cv2.copyMakeBorder(
        resim,
        bosluk,
        bosluk,
        bosluk,
        bosluk,
        cv2.BORDER_REPLICATE
    )

    gh, gw = genisletilmis.shape[:2]

    if secili_alan is None:

        dikdortgen = (
            bosluk,
            bosluk,
            w,
            h
        )

    else:

        x, y, rw, rh = secili_alan

        dikdortgen = (
            x + bosluk,
            y + bosluk,
            rw,
            rh
        )

    maske = np.zeros(
        (gh, gw),
        dtype=np.uint8
    )

    arka_model = np.zeros(
        (1, 65),
        np.float64
    )

    on_model = np.zeros(
        (1, 65),
        np.float64
    )

    cv2.grabCut(
        genisletilmis,
        maske,
        dikdortgen,
        arka_model,
        on_model,
        5,
        cv2.GC_INIT_WITH_RECT
    )

    yaprak_maskesi = maske_olustur(
        (maske == cv2.GC_FGD) |
        (maske == cv2.GC_PR_FGD)
    )

    # Eklenen kenar boşluklarını kaldır.
    yaprak_maskesi = yaprak_maskesi[
        bosluk:bosluk + h,
        bosluk:bosluk + w
    ]

    yaprak_maskesi = cv2.morphologyEx(
        yaprak_maskesi,
        cv2.MORPH_CLOSE,
        kernel(5)
    )

    yaprak_maskesi = en_buyuk_bolge(
        yaprak_maskesi
    )

    # Yaprak sapını temizle.
    yaprak_maskesi = sap_temizle(
        yaprak_maskesi
    )

    alan = cv2.countNonZero(yaprak_maskesi)

    if alan == 0:

        raise ValueError(
            "Yaprak alanı bulunamadı."
        )

    if alan > h * w * 0.97:

        raise ValueError(
            "Arka plan güvenilir şekilde ayrılamadı.\n"
            "Yaprak Alanını Seç butonunu kullanınız."
        )

    return yaprak_maskesi


# =====================================================
# 6. HASTALIKLI BÖLGE TESPİTİ
# =====================================================

def hastalik_tespit(resim, yaprak_maskesi):

    filtreli = cv2.medianBlur(resim, 3)

    hsv = cv2.cvtColor(
        filtreli,
        cv2.COLOR_BGR2HSV
    )

    lab = cv2.cvtColor(
        filtreli,
        cv2.COLOR_BGR2LAB
    )

    H, S, V = cv2.split(hsv)
    L, A, B = cv2.split(lab)

    # Renk farklarında taşmayı önlemek için
    # sayısal veri tipini değiştir.
    H = H.astype(np.float32)
    S = S.astype(np.float32)
    V = V.astype(np.float32)

    L = L.astype(np.float32)
    A = A.astype(np.float32)
    B = B.astype(np.float32)

    ic_bolge = yaprak_maskesi > 0

    toplam_alan = cv2.countNonZero(
        yaprak_maskesi
    )

    _, _, w, h = cv2.boundingRect(
        yaprak_maskesi
    )

    boyut = min(w, h)

    # -------------------------------------------------
    # Yaprağın doğal rengini belirle
    # -------------------------------------------------

    yesil = (
        (H >= 35) &
        (H <= 95) &
        (S >= 40) &
        (V >= 45) &
        ic_bolge
    )

    if np.count_nonzero(yesil) >= toplam_alan * 0.05:

        dogal_h = np.median(H[yesil])
        dogal_a = np.median(A[yesil])

    else:

        dogal_h = np.median(H[ic_bolge])
        dogal_a = np.median(A[ic_bolge])

    # -------------------------------------------------
    # Kahverengi lekeler
    # -------------------------------------------------

    kahverengi = (
        ((H <= 23) | (H >= 170)) &
        (S >= 45) &
        (V >= 20) &
        (A >= 130) &
        ic_bolge
    )

    # -------------------------------------------------
    # Sarı lekeler
    # -------------------------------------------------

    sari = (
        (H >= 18) &
        (H <= 34) &
        (S >= 65) &
        (V >= 80) &
        (H < dogal_h - 7) &
        (A > dogal_a + 8) &
        ic_bolge
    )

    # Doğal sarı damarları temizle.
    sari_maskesi = maske_olustur(sari)

    damar_boyutu = max(
        3,
        int(boyut * 0.025)
    )

    damar_boyutu = min(damar_boyutu, 51)

    sari_maskesi = cv2.morphologyEx(
        sari_maskesi,
        cv2.MORPH_OPEN,
        kernel(damar_boyutu)
    )

    # -------------------------------------------------
    # Siyah ve koyu lekeler
    # -------------------------------------------------

    koyu = (
        (V <= 70) &
        (L <= 75) &
        (
            (A >= 125) |
            (S <= 45)
        ) &
        ic_bolge
    )

    # -------------------------------------------------
    # Beyazımsı lekeler
    # -------------------------------------------------

    # Yaprak kenarındaki beyaz arka planın
    # hastalık olarak algılanmasını azalt.
    ic_maske = cv2.erode(
        yaprak_maskesi,
        kernel(max(3, int(boyut * 0.008)))
    )

    beyaz = (
        (S <= 55) &
        (V >= 175) &
        (V <= 245) &
        (A >= 120) &
        (ic_maske > 0)
    )

    beyaz_maskesi = maske_olustur(beyaz)

    beyaz_maskesi = cv2.morphologyEx(
        beyaz_maskesi,
        cv2.MORPH_OPEN,
        kernel(max(3, int(boyut * 0.008)))
    )

    # -------------------------------------------------
    # Tüm hastalık maskelerini birleştir
    # -------------------------------------------------

    hastalik_maskesi = maske_olustur(
        kahverengi |
        (sari_maskesi > 0) |
        koyu |
        (beyaz_maskesi > 0)
    )

    # Yaprak dışındaki alanları çıkar.
    hastalik_maskesi = cv2.bitwise_and(
        hastalik_maskesi,
        yaprak_maskesi
    )

    # Küçük boşlukları kapat.
    hastalik_maskesi = cv2.morphologyEx(
        hastalik_maskesi,
        cv2.MORPH_CLOSE,
        kernel(3)
    )

    # Çok küçük ve anlamsız bölgeleri temizle.
    minimum_alan = max(
        8,
        int(toplam_alan * 0.0001)
    )

    hastalik_maskesi = gurultu_temizle(
        hastalik_maskesi,
        minimum_alan
    )

    # Yaprak dışına taşma olmasını önle.
    hastalik_maskesi = cv2.bitwise_and(
        hastalik_maskesi,
        yaprak_maskesi
    )

    return hastalik_maskesi


# =====================================================
# 7. ALAN HESAPLAMA
# =====================================================

def analiz_et(resim, secili_alan=None):

    yaprak_maskesi = yaprak_tespit(
        resim,
        secili_alan
    )

    hastalik_maskesi = hastalik_tespit(
        resim,
        yaprak_maskesi
    )

    toplam_alan = cv2.countNonZero(
        yaprak_maskesi
    )

    hastalikli_alan = cv2.countNonZero(
        hastalik_maskesi
    )

    belirtisiz_alan = (
        toplam_alan - hastalikli_alan
    )

    hastalik_orani = (
        hastalikli_alan / toplam_alan
    ) * 100

    belirtisiz_oran = 100 - hastalik_orani

    # Orijinal görüntüyü kopyala.
    sonuc = resim.copy()

    # Hastalıklı bölgeleri kırmızıya boya.
    sonuc[hastalik_maskesi == 255] = (
        0, 0, 255
    )

    if hastalikli_alan == 0:

        durum = "Hastalık belirtisi tespit edilmedi."

    else:

        durum = "Hastalık belirtisi tespit edildi."

    return {
        "orijinal": resim,
        "yaprak_maskesi": yaprak_maskesi,
        "hastalik_maskesi": hastalik_maskesi,
        "sonuc": sonuc,
        "toplam_alan": toplam_alan,
        "hastalikli_alan": hastalikli_alan,
        "belirtisiz_alan": belirtisiz_alan,
        "hastalik_orani": hastalik_orani,
        "belirtisiz_oran": belirtisiz_oran,
        "durum": durum
    }


# =====================================================
# 8. EXCEL RAPORU
# =====================================================

def excel_gorsel_ekle(ws, yol, konum):

    gorsel = ExcelImage(str(yol))

    olcek = min(
        380 / gorsel.width,
        250 / gorsel.height
    )

    gorsel.width = max(
        1,
        int(gorsel.width * olcek)
    )

    gorsel.height = max(
        1,
        int(gorsel.height * olcek)
    )

    ws.add_image(gorsel, konum)


def excel_raporu(dosya_adi, sonuc, klasor):

    wb = Workbook()

    ws = wb.active
    ws.title = "Bitki Analizi"

    ws.sheet_view.showGridLines = False

    # Excel renkleri
    yesil = "174D3B"
    acik_yesil = "E8F3EC"
    kirmizi = "B91C1C"
    acik_kirmizi = "FDE8E8"
    beyaz = "FFFFFF"
    gri = "F1F5F9"

    for sutun in "ABCDEFGH":

        ws.column_dimensions[sutun].width = 15

    def birlesik_hucre(
        aralik,
        metin,
        arka_renk,
        yazi_renk,
        boyut=12,
        kalin=False,
        yatay="center"
    ):

        ws.merge_cells(aralik)

        adres = aralik.split(":")[0]

        hucre = ws[adres]
        hucre.value = metin

        hucre.font = Font(
            name="Calibri",
            size=boyut,
            bold=kalin,
            color=yazi_renk
        )

        hucre.fill = PatternFill(
            "solid",
            fgColor=arka_renk
        )

        hucre.alignment = Alignment(
            horizontal=yatay,
            vertical="center",
            wrap_text=True
        )

    # -------------------------------------------------
    # Rapor başlığı
    # -------------------------------------------------

    birlesik_hucre(
        "A1:H2",
        "BİTKİ HASTALIK TESPİT RAPORU",
        yesil,
        beyaz,
        20,
        True
    )

    ws.row_dimensions[1].height = 25
    ws.row_dimensions[2].height = 25

    birlesik_hucre(
        "A4:H4",
        f"Görüntü: {dosya_adi}",
        gri,
        yesil,
        11,
        False,
        "left"
    )

    birlesik_hucre(
        "A5:H5",
        "Analiz Tarihi: " +
        datetime.now().strftime("%d.%m.%Y %H:%M"),
        gri,
        yesil,
        11,
        False,
        "left"
    )

    ws.row_dimensions[4].height = 24
    ws.row_dimensions[5].height = 24

    # -------------------------------------------------
    # Ölçüm tablosu
    # -------------------------------------------------

    birlesik_hucre(
        "A7:F7",
        "ÖLÇÜM",
        yesil,
        beyaz,
        12,
        True
    )

    birlesik_hucre(
        "G7:H7",
        "SONUÇ",
        yesil,
        beyaz,
        12,
        True
    )

    ws.row_dimensions[7].height = 26

    veriler = [
        (
            "Toplam Yaprak Alanı (px²)",
            sonuc["toplam_alan"]
        ),
        (
            "Hastalıklı Alan (px²)",
            sonuc["hastalikli_alan"]
        ),
        (
            "Belirti Tespit Edilmeyen Alan (px²)",
            sonuc["belirtisiz_alan"]
        ),
        (
            "Hastalık Oranı",
            sonuc["hastalik_orani"] / 100
        ),
        (
            "Belirti Tespit Edilmeyen Alan Oranı",
            sonuc["belirtisiz_oran"] / 100
        )
    ]

    for satir, (baslik, deger) in enumerate(
        veriler,
        start=8
    ):

        if satir in [9, 11]:

            arka = acik_kirmizi
            yazi = kirmizi

        else:

            arka = acik_yesil
            yazi = yesil

        birlesik_hucre(
            f"A{satir}:F{satir}",
            baslik,
            arka,
            yazi,
            12,
            True,
            "left"
        )

        birlesik_hucre(
            f"G{satir}:H{satir}",
            deger,
            arka,
            yazi,
            12,
            True
        )

        ws.row_dimensions[satir].height = 30

        if satir in [11, 12]:

            ws[f"G{satir}"].number_format = "0.00%"

        else:

            ws[f"G{satir}"].number_format = "#,##0"

    # -------------------------------------------------
    # Analiz durumu
    # -------------------------------------------------

    hastalik_var = sonuc["hastalikli_alan"] > 0

    birlesik_hucre(
        "A14:H15",
        sonuc["durum"],
        acik_kirmizi if hastalik_var else acik_yesil,
        kirmizi if hastalik_var else yesil,
        13,
        True
    )

    # -------------------------------------------------
    # Görüntüler
    # -------------------------------------------------

    birlesik_hucre(
        "A17:D17",
        "ORİJİNAL GÖRÜNTÜ",
        yesil,
        beyaz,
        11,
        True
    )

    birlesik_hucre(
        "E17:H17",
        "HASTALIK TESPİT SONUCU",
        yesil,
        beyaz,
        11,
        True
    )

    birlesik_hucre(
        "A33:D33",
        "YAPRAK MASKESİ",
        yesil,
        beyaz,
        11,
        True
    )

    birlesik_hucre(
        "E33:H33",
        "HASTALIK MASKESİ",
        yesil,
        beyaz,
        11,
        True
    )

    for satir in range(18, 49):

        ws.row_dimensions[satir].height = 15

    ws.row_dimensions[17].height = 25
    ws.row_dimensions[33].height = 25

    excel_gorsel_ekle(
        ws,
        klasor / "orijinal.png",
        "A18"
    )

    excel_gorsel_ekle(
        ws,
        klasor / "sonuc.png",
        "E18"
    )

    excel_gorsel_ekle(
        ws,
        klasor / "yaprak_maskesi.png",
        "A34"
    )

    excel_gorsel_ekle(
        ws,
        klasor / "hastalik_maskesi.png",
        "E34"
    )

    # -------------------------------------------------
    # Açıklama
    # -------------------------------------------------

    birlesik_hucre(
        "A50:H52",
        "Hastalık belirtisi olarak tespit edilen "
        "bölgeler kırmızı renkle gösterilmiştir. "
        "Alan hesaplamaları piksel cinsindendir. "
        "Sonuçlar renk tabanlı tahminlerdir.",
        gri,
        "475569",
        10,
        False,
        "left"
    )

    # Baskı ayarları
    ws.print_options.horizontalCentered = True

    ws.sheet_properties.pageSetUpPr.fitToPage = True

    ws.page_setup.orientation = "portrait"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1

    ws.print_area = "A1:H52"

    rapor_yolu = (
        klasor / "Bitki_Analiz_Raporu.xlsx"
    )

    wb.save(rapor_yolu)

    return rapor_yolu


# =====================================================
# 9. SONUÇLARI KAYDETME
# =====================================================

def sonuclari_kaydet(dosya_yolu, sonuc):

    zaman = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )

    klasor = SONUCLAR / (
        Path(dosya_yolu).stem + "_" + zaman
    )

    klasor.mkdir(
        parents=True,
        exist_ok=True
    )

    resim_kaydet(
        klasor / "orijinal.png",
        sonuc["orijinal"]
    )

    resim_kaydet(
        klasor / "sonuc.png",
        sonuc["sonuc"]
    )

    resim_kaydet(
        klasor / "yaprak_maskesi.png",
        sonuc["yaprak_maskesi"]
    )

    resim_kaydet(
        klasor / "hastalik_maskesi.png",
        sonuc["hastalik_maskesi"]
    )

    return excel_raporu(
        Path(dosya_yolu).name,
        sonuc,
        klasor
    )


# =====================================================
# 10. KULLANICI ARAYÜZÜ
# =====================================================

class BitkiUygulamasi:

    def __init__(self, pencere):

        self.pencere = pencere

        self.pencere.title(
            "Bitki Hastalık Tespit Sistemi"
        )

        self.pencere.geometry("1200x850")
        self.pencere.minsize(950, 720)
        self.pencere.configure(bg=ARKA_PLAN)

        self.resim = None
        self.sonuc = None
        self.dosya_yolu = None
        self.secili_alan = None

        self.paneller = []
        self.gorseller = {}

        self.arayuz_olustur()

    # -------------------------------------------------
    # Arayüz tasarımı
    # -------------------------------------------------

    def arayuz_olustur(self):

        tk.Label(
            self.pencere,
            text="BİTKİ HASTALIK TESPİT SİSTEMİ",
            font=("Arial", 23, "bold"),
            bg=YESIL,
            fg=BEYAZ,
            pady=18
        ).pack(fill="x")

        tk.Label(
            self.pencere,
            text=(
                "Görüntü İşleme • Hastalık Tespiti "
                "• Alan Hesaplama"
            ),
            font=("Arial", 12),
            bg=ARKA_PLAN,
            fg="#475569",
            pady=10
        ).pack()

        buton_alani = tk.Frame(
            self.pencere,
            bg=ARKA_PLAN
        )

        buton_alani.pack(pady=8)

        butonlar = [
            (
                "Görüntü Seç",
                self.goruntu_sec,
                "#2563EB"
            ),
            (
                "Yaprak Alanını Seç",
                self.alan_sec,
                "#64748B"
            ),
            (
                "Analiz Et",
                self.analiz_baslat,
                "#15803D"
            ),
            (
                "Excel'e Kaydet",
                self.rapor_kaydet,
                "#0F766E"
            ),
            (
                "Temizle",
                self.temizle,
                KIRMIZI
            )
        ]

        for metin, komut, renk in butonlar:

            tk.Button(
                buton_alani,
                text=metin,
                command=komut,
                font=("Arial", 11, "bold"),
                bg=renk,
                fg=BEYAZ,
                padx=15,
                pady=10,
                relief="flat",
                cursor="hand2"
            ).pack(side="left", padx=5)

        # ---------------------------------------------
        # Ölçüm kartları
        # ---------------------------------------------

        kart_alani = tk.Frame(
            self.pencere,
            bg=ARKA_PLAN
        )

        kart_alani.pack(
            fill="x",
            padx=25,
            pady=10
        )

        self.olcumler = []

        kartlar = [
            ("TOPLAM YAPRAK ALANI", YESIL),
            ("HASTALIKLI ALAN", KIRMIZI),
            ("HASTALIK ORANI", KIRMIZI)
        ]

        for i, (baslik, renk) in enumerate(kartlar):

            kart = tk.Frame(
                kart_alani,
                bg=BEYAZ,
                highlightbackground="#CBD5E1",
                highlightthickness=1
            )

            kart.grid(
                row=0,
                column=i,
                padx=6,
                sticky="nsew"
            )

            kart_alani.grid_columnconfigure(
                i,
                weight=1
            )

            tk.Label(
                kart,
                text=baslik,
                font=("Arial", 11, "bold"),
                bg=BEYAZ,
                fg="#64748B",
                pady=8
            ).pack()

            deger = tk.Label(
                kart,
                text="—",
                font=("Arial", 22, "bold"),
                bg=BEYAZ,
                fg=renk,
                pady=8
            )

            deger.pack()

            self.olcumler.append(deger)

        self.analiz_durumu = tk.Label(
            self.pencere,
            text="Analiz için görüntü seçiniz.",
            font=("Arial", 12, "bold"),
            bg=ACIK_YESIL,
            fg=YESIL,
            pady=10
        )

        self.analiz_durumu.pack(
            fill="x",
            padx=30,
            pady=5
        )

        # ---------------------------------------------
        # Görüntü panelleri
        # ---------------------------------------------

        gorsel_alani = tk.Frame(
            self.pencere,
            bg=ARKA_PLAN
        )

        gorsel_alani.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=5
        )

        basliklar = [
            "1. Orijinal Görüntü",
            "2. Yaprak Maskesi",
            "3. Hastalık Maskesi",
            "4. Hastalık Tespit Sonucu"
        ]

        for i, metin in enumerate(basliklar):

            kutu = tk.Frame(
                gorsel_alani,
                bg=BEYAZ,
                highlightbackground="#CBD5E1",
                highlightthickness=1
            )

            kutu.grid(
                row=i // 2,
                column=i % 2,
                padx=8,
                pady=8,
                sticky="nsew"
            )

            tk.Label(
                kutu,
                text=metin,
                font=("Arial", 12, "bold"),
                bg=YESIL,
                fg=BEYAZ,
                pady=7
            ).pack(fill="x")

            panel = tk.Label(
                kutu,
                text="Görüntü bekleniyor",
                bg=BEYAZ,
                fg="#64748B"
            )

            panel.pack(
                fill="both",
                expand=True
            )

            self.paneller.append(panel)

        for i in range(2):

            gorsel_alani.grid_columnconfigure(
                i,
                weight=1,
                uniform="sutun"
            )

            gorsel_alani.grid_rowconfigure(
                i,
                weight=1,
                uniform="satir"
            )

        self.durum = tk.Label(
            self.pencere,
            text="Sistem hazır.",
            font=("Arial", 10),
            bg=YESIL,
            fg=BEYAZ,
            pady=8
        )

        self.durum.pack(fill="x")

    # -------------------------------------------------
    # Görüntü gösterme
    # -------------------------------------------------

    def goruntu_goster(self, resim, panel_no):

        if len(resim.shape) == 2:

            rgb = cv2.cvtColor(
                resim,
                cv2.COLOR_GRAY2RGB
            )

        else:

            rgb = cv2.cvtColor(
                resim,
                cv2.COLOR_BGR2RGB
            )

        pil_resim = Image.fromarray(rgb)

        pil_resim = ImageOps.contain(
            pil_resim,
            (440, 205),
            Image.Resampling.LANCZOS
        )

        tk_resim = ImageTk.PhotoImage(
            pil_resim
        )

        self.gorseller[panel_no] = tk_resim

        self.paneller[panel_no].configure(
            image=tk_resim,
            text=""
        )

    # -------------------------------------------------
    # Görüntü seçme
    # -------------------------------------------------

    def goruntu_sec(self):

        yol = filedialog.askopenfilename(
            title="Bitki görüntüsü seçiniz",
            filetypes=[
                (
                    "Görüntü Dosyaları",
                    "*.jpg *.jpeg *.png *.bmp *.webp"
                ),
                (
                    "Tüm Dosyalar",
                    "*.*"
                )
            ]
        )

        if not yol:
            return

        try:

            resim = resim_oku(yol)

            self.temizle()

            self.resim = resim
            self.dosya_yolu = yol

            self.goruntu_goster(
                self.resim,
                0
            )

            self.durum.config(
                text=(
                    f"Seçilen görüntü: "
                    f"{Path(yol).name}"
                )
            )

        except Exception as hata:

            messagebox.showerror(
                "Hata",
                str(hata)
            )

    # -------------------------------------------------
    # Yaprak alanını elle seçme
    # -------------------------------------------------

    def alan_sec(self):

        if self.resim is None:

            messagebox.showwarning(
                "Uyarı",
                "Önce görüntü seçiniz."
            )

            return

        messagebox.showinfo(
            "Yaprak Alanı",
            "Fare ile yaprağın etrafına dikdörtgen çiziniz.\n"
            "Yaprağın tamamını içine alınız.\n"
            "ENTER tuşuna basarak onaylayınız."
        )

        h, w = self.resim.shape[:2]

        olcek = min(
            1,
            1000 / w,
            700 / h
        )

        onizleme = cv2.resize(
            self.resim,
            (
                max(1, int(w * olcek)),
                max(1, int(h * olcek))
            )
        )

        x, y, rw, rh = cv2.selectROI(
            "Yaprak Alanini Seciniz",
            onizleme,
            showCrosshair=True,
            fromCenter=False
        )

        cv2.destroyAllWindows()

        if rw <= 0 or rh <= 0:
            return

        sx = onizleme.shape[1] / w
        sy = onizleme.shape[0] / h

        x1 = max(0, int(x / sx))
        y1 = max(0, int(y / sy))

        x2 = min(w, int((x + rw) / sx))
        y2 = min(h, int((y + rh) / sy))

        if x2 <= x1 or y2 <= y1:
            return

        self.secili_alan = (
            x1,
            y1,
            x2 - x1,
            y2 - y1
        )

        self.sonuc = None

        self.analiz_panellerini_temizle()

        self.durum.config(
            text="Yaprak alanı seçildi. Analiz edebilirsiniz."
        )

    # -------------------------------------------------
    # Analizi başlatma
    # -------------------------------------------------

    def analiz_baslat(self):

        if self.resim is None:

            messagebox.showwarning(
                "Uyarı",
                "Önce bir görüntü seçiniz."
            )

            return

        self.sonuc = None
        self.analiz_panellerini_temizle()

        try:

            self.durum.config(
                text="Görüntü analiz ediliyor..."
            )

            self.pencere.update_idletasks()

            self.sonuc = analiz_et(
                self.resim,
                self.secili_alan
            )

            self.goruntu_goster(
                self.sonuc["orijinal"],
                0
            )

            self.goruntu_goster(
                self.sonuc["yaprak_maskesi"],
                1
            )

            self.goruntu_goster(
                self.sonuc["hastalik_maskesi"],
                2
            )

            self.goruntu_goster(
                self.sonuc["sonuc"],
                3
            )

            toplam = self.sonuc["toplam_alan"]
            hastalikli = self.sonuc["hastalikli_alan"]
            oran = self.sonuc["hastalik_orani"]

            self.olcumler[0].config(
                text=f"{toplam:,} px²"
            )

            self.olcumler[1].config(
                text=f"{hastalikli:,} px²"
            )

            self.olcumler[2].config(
                text=f"%{oran:.2f}"
            )

            if hastalikli == 0:

                self.analiz_durumu.config(
                    text=(
                        "Hastalık belirtisi "
                        "tespit edilmedi."
                    ),
                    bg="#DCFCE7",
                    fg="#166534"
                )

            else:

                self.analiz_durumu.config(
                    text=(
                        "Hastalık belirtisi "
                        "tespit edildi."
                    ),
                    bg="#FEE2E2",
                    fg=KIRMIZI
                )

            self.durum.config(
                text=(
                    "Analiz tamamlandı. "
                    "Maskeleri kontrol ederek Excel'e kaydediniz."
                )
            )

        except Exception as hata:

            self.sonuc = None

            self.durum.config(
                text="Analiz gerçekleştirilemedi."
            )

            messagebox.showerror(
                "Analiz Hatası",
                str(hata)
            )

    # -------------------------------------------------
    # Excel raporunu kaydetme
    # -------------------------------------------------

    def rapor_kaydet(self):

        if self.sonuc is None:

            messagebox.showwarning(
                "Uyarı",
                "Önce görüntüyü analiz ediniz."
            )

            return

        try:

            yol = sonuclari_kaydet(
                self.dosya_yolu,
                self.sonuc
            )

            self.durum.config(
                text="Excel raporu başarıyla kaydedildi."
            )

            messagebox.showinfo(
                "Başarılı",
                f"Excel raporu oluşturuldu.\n\n{yol}"
            )

        except Exception as hata:

            messagebox.showerror(
                "Kayıt Hatası",
                str(hata)
            )

    # -------------------------------------------------
    # Analiz panellerini temizleme
    # -------------------------------------------------

    def analiz_panellerini_temizle(self):

        for i in range(1, 4):

            self.paneller[i].configure(
                image="",
                text="Görüntü bekleniyor"
            )

            self.gorseller.pop(i, None)

        for olcum in self.olcumler:

            olcum.config(text="—")

        self.analiz_durumu.config(
            text="Analiz bekleniyor.",
            bg=ACIK_YESIL,
            fg=YESIL
        )

    # -------------------------------------------------
    # Tüm ekranı temizleme
    # -------------------------------------------------

    def temizle(self):

        self.resim = None
        self.sonuc = None
        self.dosya_yolu = None
        self.secili_alan = None

        for panel in self.paneller:

            panel.configure(
                image="",
                text="Görüntü bekleniyor"
            )

        self.gorseller.clear()

        for olcum in self.olcumler:

            olcum.config(text="—")

        self.analiz_durumu.config(
            text="Analiz için görüntü seçiniz.",
            bg=ACIK_YESIL,
            fg=YESIL
        )

        self.durum.config(
            text="Sistem hazır."
        )


# =====================================================
# 11. PROGRAMI BAŞLATMA
# =====================================================

if __name__ == "__main__":

    pencere = tk.Tk()

    uygulama = BitkiUygulamasi(pencere)

    pencere.mainloop()