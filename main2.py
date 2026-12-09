"""Beyaz arka planli tek yaprak: renk tabanli belirti tahmini.

Kullanim:
    python bitki_analizi_v6_2.py [resim veya klasor] [--no-gui]

Referans maskeler (dogrulama icin):
    --referans klasor
    Dosya adlari: <resim_adi>_yaprak.png ve <resim_adi>_belirti.png (beyaz = pozitif)

Not: Kod kesin hastalik tanisi koymaz, yalnizca renk tabanli belirti alani tahmini yapar.
"""
import argparse
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple, Optional

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

ROOT = Path(__file__).resolve().parent
RESIM_UZANTILARI = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
SURUM = 'V6.2'

# (ust sinir %, etiket): belirti orani ilk uygun sinira gore adlandirilir.
YOGUNLUK_SINIFLARI = [
    (0, 'Belirti tespit edilmedi'),
    (5, 'Cok dusuk'),
    (15, 'Hafif'),
    (30, 'Orta'),
    (50, 'Yuksek'),
    (100, 'Cok yuksek'),
]

UYARI_HOMOJEN_SARI = 'Olası dogal sari renk veya yaygin kloroz; kesin tani konulamaz'
HOMOJEN_SARI_ESIGI = 80  # Yaprak alaninin bu yuzdesi sari adaysa yaprak "homojen sari" sayilir.

BELIRTI_RENKLERI = ('kahverengi', 'sari', 'siyah', 'beyaz')


# =====================================================
# 1. YARDIMCI FONKSIYONLAR
# =====================================================

def oku(yol, bayrak=cv2.IMREAD_COLOR):
    """Turkce karakterli yollarda da calisan goruntu okuma."""
    im = cv2.imdecode(np.fromfile(yol, dtype=np.uint8), bayrak)
    if im is None:
        raise ValueError(f'Goruntu okunamadi: {yol}')
    return im


def kaydet(yol, im):
    """Turkce karakterli yollarda da calisan PNG kaydetme."""
    basarili, veri = cv2.imencode('.png', im)
    if not basarili:
        raise IOError(str(yol))
    veri.tofile(yol)


def kernel(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def tek(n, alt=1, ust=31):
    """n'i yuvarlayip tek sayiya cevirir ve [alt, ust] araligina sikistirir."""
    return max(alt, min(ust, int(round(n)) | 1))


def maske(bool_dizi):
    """Boolean diziyi 0/255 maskeye cevirir."""
    return bool_dizi.astype(np.uint8) * 255


def en_buyuk(m):
    """Maskedeki en buyuk bagli bileseni dondurur."""
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        raise ValueError('Yaprak bulunamadi')
    return maske(etiket == 1 + np.argmax(ist[1:, cv2.CC_STAT_AREA]))


def yerel_yogunluk(m, boyut, oran, alt=7, ust=101):
    """Maskenin yerel doluluk oranini (0-1) hesaplar (kutu ortalamasi)."""
    k = tek(boyut * oran, alt, ust)
    return cv2.blur(m.astype(np.float32), (k, k))


# =====================================================
# 2. YAPRAK SEGMENTASYONU
# =====================================================

def kenar_bandi_mi(x, y, bw, bh, alan, h, w):
    """Goruntu kenarina yapisik, tum genislik/yuksekligi kaplayan bantlari tanir."""
    kenarda = x == 0 or y == 0 or x + bw == w or y + bh == h
    if not kenarda:
        return False
    yatay = bw >= .97 * w and (bh < .55 * h or alan >= .85 * bw * bh)
    dikey = bh >= .97 * h and (bw < .55 * w or alan >= .85 * bw * bh)
    return yatay or dikey


def yaprak_adayi_sec(im):
    """Renkli veya koyu bilesenlerden, bant olmayan en buyugunu yaprak olarak secer."""
    h, w = im.shape[:2]
    _, S, V = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))

    aday = maske((S >= 22) | (V < 205))
    aday = cv2.morphologyEx(aday, cv2.MORPH_CLOSE, kernel(tek(min(h, w) * .005)))

    n, etiket, ist, _ = cv2.connectedComponentsWithStats(aday, 8)
    adaylar = []
    for i in range(1, n):
        x, y, bw, bh, alan = ist[i]
        if alan < .001 * h * w or kenar_bandi_mi(x, y, bw, bh, alan, h, w):
            continue
        bolge = etiket == i
        renkli_oran = np.mean((S[bolge] >= 25) & (V[bolge] >= 35))
        if renkli_oran < .08:
            continue
        adaylar.append((alan, i))

    if not adaylar:
        raise ValueError('Gecerli yaprak bulunamadi; arka plani kontrol edin')

    m = maske(etiket == max(adaylar)[1])
    if cv2.countNonZero(m) > .95 * h * w:
        raise ValueError('Arka plan ayrilamadi veya yaprak kadraji dolduruyor')
    return m


def kucuk_bosluklari_doldur(m):
    """Yaprak icindeki kucuk bosluklari doku varsayar; buyuk beyaz bosluklari korur.

    Beyaz leke ile gercek delik kesin ayirt edilemedigi icin bu bir varsayimdir.
    """
    kontur, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dolu = np.zeros_like(m)
    cv2.drawContours(dolu, kontur, -1, 255, cv2.FILLED)

    bosluk = cv2.bitwise_and(dolu, cv2.bitwise_not(m))
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(bosluk, connectivity=8)

    limit = .02 * cv2.countNonZero(dolu)
    for i in range(1, n):
        if ist[i, cv2.CC_STAT_AREA] <= limit:
            m[etiket == i] = 255
    return m


def sap_temizle(m, onceki_alan):
    """Morfolojik opening ile ince sapi ayirir.

    Her aday orijinal maskeden uretilir; alan kaybi %5'i gecmeyen
    en agresif (en buyuk cekirdekli) aday kazanir.
    """
    _, _, bw, bh = cv2.boundingRect(m)
    orijinal = m.copy()
    sonuc = m
    for oran in (.025, .035, .045):
        aday = cv2.morphologyEx(orijinal, cv2.MORPH_OPEN, kernel(tek(min(bw, bh) * oran, 3, 101)))
        if cv2.countNonZero(aday):
            aday = en_buyuk(aday)
            if cv2.countNonZero(aday) >= .95 * onceki_alan:
                sonuc = aday
    return sonuc


def yaprak_bul(im, sap=True):
    """Yaprak maskesini ve sap/kenar olarak cikarilan piksel sayisini dondurur."""
    m = kucuk_bosluklari_doldur(yaprak_adayi_sec(im))
    onceki_alan = cv2.countNonZero(m)
    if sap:
        m = sap_temizle(m, onceki_alan)
    return m, onceki_alan - cv2.countNonZero(m)


# =====================================================
# 3. RENK KANALLARI
# =====================================================

class Kanallar(NamedTuple):
    """HSV, LAB ve (int16) R-G kanallari."""
    H: np.ndarray
    S: np.ndarray
    V: np.ndarray
    L: np.ndarray
    A: np.ndarray
    B: np.ndarray
    R: np.ndarray
    G: np.ndarray


def kanallari_cikar(f, clahe=False):
    """Goruntuden renk kanallarini cikarir; istenirse once CLAHE uygular."""
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
    if clahe:
        L, A, B = cv2.split(lab)
        parlak = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(L)
        f = cv2.cvtColor(cv2.merge((parlak, A, B)), cv2.COLOR_LAB2BGR)
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)

    H, S, V = cv2.split(cv2.cvtColor(f, cv2.COLOR_BGR2HSV))
    L, A, B = cv2.split(lab)
    _, G, R = [x.astype(np.int16) for x in cv2.split(f)]
    return Kanallar(H, S, V, L, A, B, R, G)


# =====================================================
# 4. BELIRTI TESPITLERI
# =====================================================

def kahverengi_tespit(k, ic, boyut):
    """Kahverengi aday pikselleri; zayif adaylar yerel destek ister."""
    aday = (
        ((k.H <= 22) | (k.H >= 170))
        & (k.S >= 45) & (k.V >= 25) & (k.V <= 250)
        & (k.L >= 20) & (k.L <= 245)
        & (k.A >= 132) & (k.A <= 190)
        & (k.B >= 120) & (k.B <= 195)
        & ic
    )
    guclu = (k.S >= 65) & (k.A >= 137)
    destekli = yerel_yogunluk(aday, boyut, .018) >= .55
    return aday & (guclu | destekli)


def yesil_doku_mu(k):
    """Yesil baskin pikseller (kahverengi maskesinden elenir)."""
    return (k.H >= 25) & (k.H <= 85) & (k.G > k.R + 12)


class SariTespit(NamedTuple):
    maske: np.ndarray
    aday_orani: float   # Sari aday piksellerin yaprak icindeki yuzdesi
    medyan_a: float     # Yaprak baskin renginin LAB A medyani
    medyan_b: float     # Yaprak baskin renginin LAB B medyani
    homojen: bool       # Yaprak neredeyse tamamen sari mi


def baskin_renk_medyanlari(k, ic, kahverengi):
    """Kahverengi ve koyu dokular disinda kalan baskin yaprak renginin medyanlari."""
    baz = ic & ~kahverengi & (k.H >= 18) & (k.H <= 95) & (k.V >= 60) & (k.S >= 35)
    if np.count_nonzero(baz) < .1 * np.count_nonzero(ic):
        baz = ic
    return float(np.median(k.A[baz])), float(np.median(k.B[baz])), float(np.median(k.H[baz]))


def sari_tespit(k, ic, kahverengi, yakin, boyut):
    """Sari belirti (halo, guclu sari, kloroz) tespiti.

    Yaprak homojen sariysa kesin tani konmaz; yalnizca yerel sapmalar isaretlenir.
    """
    def yog(m, oran):
        return yerel_yogunluk(m, boyut, oran)

    guclu = (
        (k.H >= 18) & (k.H <= 32) & (k.S >= 85) & (k.V >= 75)
        & (k.A >= 123) & (k.B >= 155) & (k.R >= k.G - 5) & ic
    )
    halo = (
        (k.H >= 18) & (k.H <= 34) & (k.S >= 75) & (k.V >= 60) & (k.L >= 60)
        & (k.A >= 120) & (k.B >= 155) & (k.R >= k.G - 12) & yakin & ic
    )
    aday = (
        (k.H >= 18) & (k.H <= 36) & (k.S >= 60) & (k.V >= 75)
        & (k.A >= 101) & (k.B >= 150) & (k.R >= k.G * .78) & ic
    )

    # Yapragin kendi baskin rengine gore sapma.
    med_a, med_b, med_h = baskin_renk_medyanlari(k, ic, kahverengi)
    fark_a = k.A.astype(np.float32) - med_a
    fark_b = k.B.astype(np.float32) - med_b
    sapmali = ((fark_a >= 5) & (fark_b >= 4)) | ((k.H.astype(np.float32) <= med_h - 6) & (fark_a >= 1))

    aday_orani = 100 * np.count_nonzero(aday | guclu | halo) / np.count_nonzero(ic)
    homojen = aday_orani >= HOMOJEN_SARI_ESIGI

    kloroz = aday & sapmali & (yog(aday & sapmali, .035) >= .40)
    sari = kloroz | (halo & sapmali) | (guclu & sapmali)
    if not homojen:
        sari |= guclu & (yog(guclu, .035) >= .55) & ((med_h < 39) | yakin | sapmali)

    # Ince cizgileri (damar vb.) ele; genis alanlari koru.
    genis = cv2.morphologyEx(maske(sari), cv2.MORPH_OPEN, kernel(tek(boyut * .012, 3, 31)))
    genis = cv2.dilate(genis, kernel(tek(boyut * .008, 3, 21))) > 0
    sari &= genis | (yog(sari, .025) >= .45)

    # Doygun yesil baskin yaprakta ince sari damar/sap adaylarini sinirla.
    if med_h >= 39 and med_a < 100:
        sari &= (yog(sari, .035) >= .60) | (yakin & genis)

    return SariTespit(sari, aday_orani, med_a, med_b, homojen)


def siyah_tespit(k):
    """Siyah ve koyu belirtiler; koyu yesil golgeleri elemek icin renk kosulu vardir."""
    cok_koyu = (k.V <= 75) & (k.L <= 75) & ((k.A >= 125) | (k.S <= 45) | (k.H >= 90))
    koyu_mavi_mor = (k.H >= 95) & (k.H <= 165) & (k.V <= 135) & (k.L <= 100)
    return cok_koyu | koyu_mavi_mor


def beyaz_tespit(k, yaprak, boyut):
    """Beyaz belirtiler; tam beyaz parlamalar disarida birakilir (cok beyaz belirtiler kacabilir)."""
    ic_bolge = cv2.erode(yaprak, kernel(tek(boyut * .008, 3, 31))) > 0
    parlama = (k.V >= 250) & (k.S <= 10)

    genis_aday = (
        (k.S <= 85) & (k.V >= 165) & (k.L >= 155)
        & (k.A >= 115) & (k.A <= 145) & (k.B >= 110) & (k.B <= 158)
        & ~parlama & ic_bolge
    )
    genis_aday &= (k.S <= 45) | (k.A >= 120)
    # Damar ve yesil yuzeyi sinirla.
    genis_aday &= (k.A >= 122) | ((k.S <= 35) & (k.B <= 145))

    siki_aday = (
        (k.S <= 65) & (k.V >= 175) & (k.L >= 165)
        & (k.A >= 118) & (k.A <= 140) & (k.B >= 112) & (k.B <= 148)
        & ~parlama & ic_bolge
    )

    yogun = yerel_yogunluk(genis_aday, boyut, .025, 7, 61) >= .25
    return siki_aday | (genis_aday & yogun)


def bilesen_filtrele(m, yaprak, boyut, minimum_alan):
    """Kucuk bosluklari kapatir, yaprak disini keser, kucuk bilesenleri eler.

    Opening yerine bilesen filtresi kullanilir: kucuk ince lekeler korunur.
    """
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel(tek(boyut * .004, 1, 9)))
    m = cv2.bitwise_and(m, yaprak)
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    tut = np.zeros(n, bool)
    tut[1:] = ist[1:, cv2.CC_STAT_AREA] >= minimum_alan
    return maske(tut[etiket])


# =====================================================
# 5. ANALIZ
# =====================================================

@dataclass
class Sonuc:
    uyari: str
    aday_orani: float
    medyan_a: float
    medyan_b: float
    yaprak: np.ndarray
    belirti: np.ndarray
    ham: dict
    temiz: dict
    alan: int
    hastalik_px: int
    oran: float
    bolgeler: list
    cikarilan: int
    seviye: str
    panel: np.ndarray
    sure: float


def yogunluk_sinifi(oran):
    return next(etiket for sinir, etiket in YOGUNLUK_SINIFLARI if oran <= sinir)


def panel_olustur(orijinal, isaretli, oran):
    """Orijinal ve kirmizi isaretli goruntuyu basliklariyla yan yana birlestirir."""
    paneller = []
    for img, baslik in [(orijinal, 'ORIJINAL'), (isaretli, f'BELIRTI: %{oran:.2f}')]:
        p = cv2.copyMakeBorder(img, 50, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        yazi_boyutu = min(.8, img.shape[1] / 400)
        cv2.putText(p, baslik, (5, 30), cv2.FONT_HERSHEY_SIMPLEX, yazi_boyutu,
                    (0, 0, 0), 1, cv2.LINE_AA)
        paneller.append(p)
    return cv2.hconcat(paneller)


def analiz(im, clahe=False, sap=True):
    baslangic = time.perf_counter()

    f = cv2.medianBlur(im, 3)
    yaprak, cikarilan = yaprak_bul(f, sap)
    ic = yaprak > 0
    alan = cv2.countNonZero(yaprak)
    if not alan:
        raise ValueError('Bos yaprak maskesi')

    k = kanallari_cikar(f, clahe)
    _, _, w, h = cv2.boundingRect(yaprak)
    boyut = min(w, h)

    kahverengi = kahverengi_tespit(k, ic, boyut)
    yakin = cv2.dilate(maske(kahverengi), kernel(tek(boyut * .018, 3, 51))) > 0
    sari = sari_tespit(k, ic, kahverengi, yakin, boyut)
    siyah = siyah_tespit(k)
    beyaz = beyaz_tespit(k, yaprak, boyut)
    kahverengi &= ~yesil_doku_mu(k)

    ham = {
        renk: maske(m & ic)
        for renk, m in zip(BELIRTI_RENKLERI, (kahverengi, sari.maske, siyah, beyaz))
    }
    minimum_alan = max(4, int(alan * .00004))
    temiz = {renk: bilesen_filtrele(m, yaprak, boyut, minimum_alan) for renk, m in ham.items()}

    belirti = np.bitwise_or.reduce(list(temiz.values()))
    hastalik_px = cv2.countNonZero(belirti)
    _, _, ist, _ = cv2.connectedComponentsWithStats(belirti, connectivity=8)
    bolgeler = ist[1:, cv2.CC_STAT_AREA].tolist()

    if hastalik_px > alan or sum(bolgeler) != hastalik_px or np.any((belirti > 0) & ~ic):
        raise ValueError('Maske alan tutarsizligi')

    oran = 100 * hastalik_px / alan
    isaretli = im.copy()
    isaretli[belirti > 0] = (0, 0, 255)
    isaretli = cv2.addWeighted(im, .25, isaretli, .75, 0)

    return Sonuc(
        uyari=UYARI_HOMOJEN_SARI if sari.homojen else '',
        aday_orani=sari.aday_orani,
        medyan_a=sari.medyan_a,
        medyan_b=sari.medyan_b,
        yaprak=yaprak,
        belirti=belirti,
        ham=ham,
        temiz=temiz,
        alan=alan,
        hastalik_px=hastalik_px,
        oran=oran,
        bolgeler=bolgeler,
        cikarilan=cikarilan,
        seviye=yogunluk_sinifi(oran),
        panel=panel_olustur(im, isaretli, oran),
        sure=time.perf_counter() - baslangic,
    )


# =====================================================
# 6. DOGRULAMA METRIKLERI
# =====================================================

class Skor(NamedTuple):
    tp: int
    fp: int
    fn: int
    precision: Optional[float]
    recall: Optional[float]
    iou: Optional[float]
    dice: Optional[float]
    f1: Optional[float]  # Ikili maskede F1 = Dice


def bol(a, b):
    return a / b if b else None


def metrik(tahmin, referans):
    p = tahmin > 0
    r = referans > 0
    tp = int(np.sum(p & r))
    fp = int(np.sum(p & ~r))
    fn = int(np.sum(~p & r))
    dice = bol(2 * tp, 2 * tp + fp + fn)
    return Skor(tp, fp, fn, bol(tp, tp + fp), bol(tp, tp + fn), bol(tp, tp + fp + fn), dice, dice)


# =====================================================
# 7. EXCEL RAPORU
# =====================================================

def bicim(wb):
    """Baslik rengi, sayi bicimi ve sutun genisliklerini ayarlar."""
    for ws in wb:
        ws.freeze_panes = 'A2'
        for hucre in ws[1]:
            hucre.font = Font(bold=True, color='FFFFFF')
            hucre.fill = PatternFill('solid', fgColor='245B36')
        for satir in ws.iter_rows(min_row=2):
            for hucre in satir:
                if isinstance(hucre.value, float):
                    hucre.number_format = '0.00'
        for sutun in ws.columns:
            en_uzun = max(len(str(h.value or '')) for h in sutun)
            ws.column_dimensions[sutun[0].column_letter].width = min(65, max(14, en_uzun + 2))


def ozet_sayfasi(wb, yol, r, clahe, sap):
    ws = wb.active
    ws.title = 'Yaprak Analizi'
    ws.append(['Olcum', 'Sonuc'])
    satirlar = [
        ('Surum', SURUM),
        ('Uyari', r.uyari),
        ('Sari aday %', r.aday_orani),
        ('Medyan LAB A', r.medyan_a),
        ('Medyan LAB B', r.medyan_b),
        ('Resim', yol.name),
        ('Toplam yaprak px', r.alan),
        ('Belirti px', r.hastalik_px),
        ('Belirti bulunmayan px', r.alan - r.hastalik_px),
        ('Belirti %', r.oran),
        ('Belirti bulunmayan %', 100 - r.oran),
        ('Bolge sayisi', len(r.bolgeler)),
        ('Yogunluk (ornek)', r.seviye),
        ('Sap/kenar cikarilan px', r.cikarilan),
        ('Analiz suresi sn', r.sure),
        ('CLAHE tum renkler', clahe),
        ('Sap temizleme', sap),
        ('Yontem', 'Renk tabanli belirti tahmini'),
    ]
    for satir in satirlar:
        ws.append(satir)


def bolgeler_sayfasi(wb, r):
    ws = wb.create_sheet('Bolgeler')
    ws.append(['No', 'Alan px', 'Yaprak alani %'])
    for no, alan in enumerate(r.bolgeler, 1):
        ws.append([no, alan, 100 * alan / r.alan])


def renk_sayfasi(wb, r):
    ws = wb.create_sheet('Renk maskeleri')
    ws.append(['Renk', 'Ham px', 'Temiz px (ortusebilir)'])
    for renk in r.ham:
        ws.append([renk, cv2.countNonZero(r.ham[renk]), cv2.countNonZero(r.temiz[renk])])


def referans_oku(yol, beklenen_sekil):
    ref = oku(yol, cv2.IMREAD_GRAYSCALE)
    if ref.shape != beklenen_sekil or not np.all(np.isin(ref, [0, 255])):
        raise ValueError(f'Referans boyutu veya ikili deger hatasi: {yol}')
    return ref


def dogrulama_sayfasi(wb, yol, r, referans_klasoru):
    """Referans maskelerle IoU/F1 hesaplar. (mutlak_hata, skorlar) dondurur."""
    ws = wb.create_sheet('Dogrulama')
    ws.append(['Maske', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'IoU', 'Dice', 'F1'])

    tahminler = {'leaf': (r.yaprak, 'yaprak'), 'final': (r.belirti, 'belirti')}
    referanslar, skorlar = {}, {}
    for anahtar, (tahmin, sonek) in tahminler.items():
        ref_yol = referans_klasoru / f'{yol.stem}_{sonek}.png'
        if not ref_yol.exists():
            ws.append([sonek + ' referans yok'])
            continue
        referanslar[anahtar] = referans_oku(ref_yol, tahmin.shape)
        skorlar[anahtar] = metrik(tahmin, referanslar[anahtar])
        ws.append([sonek, *skorlar[anahtar]])

    hata = None
    if len(referanslar) == 2:
        yaprak_ref, belirti_ref = referanslar['leaf'], referanslar['final']
        if np.any((belirti_ref > 0) & (yaprak_ref == 0)) or not np.any(yaprak_ref):
            raise ValueError('Referans belirti yaprak disinda veya yaprak bos')
        gercek = 100 * cv2.countNonZero(belirti_ref) / cv2.countNonZero(yaprak_ref)
        hata = abs(gercek - r.oran)
        ws.append(['Gercek belirti %', gercek])
        ws.append(['Mutlak hata (yuzde puan)', hata])
    ws.append(['Not: Ikili maskede F1 = Dice; tanimsiz metrikler bos birakilir.'])
    return hata, skorlar


def rapor(yol, r, referans_klasoru, clahe, sap):
    """Tek resim icin Excel raporu. (workbook, mutlak_hata, skorlar) dondurur."""
    wb = Workbook()
    ozet_sayfasi(wb, yol, r, clahe, sap)
    bolgeler_sayfasi(wb, r)
    renk_sayfasi(wb, r)
    hata, skorlar = (None, {})
    if referans_klasoru:
        hata, skorlar = dogrulama_sayfasi(wb, yol, r, referans_klasoru)
    bicim(wb)
    return wb, hata, skorlar


# =====================================================
# 8. DOSYA CIKTILARI VE ARAYUZ
# =====================================================

TOPLU_BASLIKLAR = [
    'Resim', 'Durum', 'Yaprak px', 'Belirti px', 'Belirti %', 'Sure sn',
    'Mutlak hata (puan)', 'Yaprak IoU', 'Belirti IoU', 'Belirti F1', 'Uyari',
]


def gorselleri_kaydet(klasor, r):
    gorseller = [('sonuc', r.panel), ('yaprak_maskesi', r.yaprak), ('hastalik_maskesi', r.belirti)]
    for ad, img in gorseller:
        kaydet(klasor / f'{ad}.png', img)
    for renk in r.ham:
        kaydet(klasor / f'{renk}_ham.png', r.ham[renk])
        kaydet(klasor / f'{renk}_temiz.png', r.temiz[renk])


def toplu_satir(yol, r, hata, skorlar):
    yaprak_skor = skorlar.get('leaf')
    belirti_skor = skorlar.get('final')
    return [
        yol.name, 'OK', r.alan, r.hastalik_px, r.oran, r.sure, hata,
        yaprak_skor.iou if yaprak_skor else None,
        belirti_skor.iou if belirti_skor else None,
        belirti_skor.f1 if belirti_skor else None,
        r.uyari,
    ]


def goster(r):
    """Sonuc goruntulerini ekranda gosterir (1400x750 icine sigdirir)."""
    for ad, img in [('Sonuc', r.panel), ('Yaprak', r.yaprak), ('Belirti', r.belirti)]:
        h, w = img.shape[:2]
        olcek = min(1, 1400 / w, 750 / h)
        boyut = (max(1, int(w * olcek)), max(1, int(h * olcek)))
        cv2.imshow(ad, cv2.resize(img, boyut))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def argumanlari_oku():
    ap = argparse.ArgumentParser()
    ap.add_argument('girdi', nargs='?')
    ap.add_argument('--no-gui', action='store_true')
    ap.add_argument('--toplu', action='store_true')
    ap.add_argument('--referans', type=Path)
    ap.add_argument('--clahe', action='store_true')
    ap.add_argument('--sap-yok', action='store_true')
    return ap.parse_args()


def girdi_sec(toplu):
    """Komut satirinda girdi verilmediyse dosya/klasor secim penceresi acar."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    baslangic = ROOT / 'bitkiler'
    baslangic.mkdir(exist_ok=True)
    if toplu:
        girdi = filedialog.askdirectory(initialdir=baslangic)
    else:
        girdi = filedialog.askopenfilename(
            initialdir=baslangic,
            filetypes=[('Resimler', '*.jpg *.jpeg *.png *.bmp *.webp')],
        )
    root.destroy()
    return girdi


def dosyalari_bul(girdi):
    yol = Path(girdi)
    if yol.is_dir():
        dosyalar = sorted(p for p in yol.iterdir() if p.is_file() and p.suffix.lower() in RESIM_UZANTILARI)
    else:
        dosyalar = [yol]
    if not dosyalar:
        raise ValueError('Goruntu bulunamadi')
    return dosyalar


def toplu_rapor_sonu(ws, hatalar, basarili, hatali):
    ort_hata = float(np.mean(hatalar)) if hatalar else None
    ws.append(['MAE', None, None, None, None, None, ort_hata])
    ws.append(['Basarili', basarili])
    ws.append(['Hatali', hatali])
    ws.append(['MAE ornek sayisi', len(hatalar)])


def main():
    a = argumanlari_oku()

    if not a.girdi:
        a.girdi = girdi_sec(a.toplu)
        if not a.girdi:
            return
    dosyalar = dosyalari_bul(a.girdi)

    calisma_id = datetime.now().strftime('%d.%m.%Y - %H.%M.%S')
    cikti_klasoru = ROOT / 'sonuclar' / calisma_id
    rapor_klasoru = ROOT / 'raporlar' / calisma_id
    cikti_klasoru.mkdir(parents=True, exist_ok=True)
    rapor_klasoru.mkdir(parents=True, exist_ok=True)

    toplu = Workbook()
    ws = toplu.active
    ws.title = 'Toplu Analiz'
    ws.append(TOPLU_BASLIKLAR)

    hatalar, basarili, hatali = [], 0, 0
    sap = not a.sap_yok

    for yol in dosyalar:
        try:
            r = analiz(oku(yol), a.clahe, sap)
            wb, hata, skorlar = rapor(yol, r, a.referans, a.clahe, sap)

            klasor = cikti_klasoru / yol.name
            klasor.mkdir(exist_ok=True)
            gorselleri_kaydet(klasor, r)
            wb.save(rapor_klasoru / f'{yol.name}_analizi.xlsx')

            ws.append(toplu_satir(yol, r, hata, skorlar))
            basarili += 1
            if hata is not None:
                hatalar.append(hata)
            if r.uyari:
                print(r.uyari)
            print(f'{yol.name}: %{r.oran:.2f}')
        except Exception as hata_mesaji:
            hatali += 1
            ws.append([yol.name, str(hata_mesaji)])
            print(f'HATA {yol.name}: {hata_mesaji}')
            continue

        if not a.no_gui and len(dosyalar) == 1:
            try:
                goster(r)
            except Exception as hata_mesaji:
                print(f'Gosterim hatasi {yol.name}: {hata_mesaji}')

    toplu_rapor_sonu(ws, hatalar, basarili, hatali)
    bicim(toplu)
    toplu.save(rapor_klasoru / 'toplu_analiz.xlsx')


if __name__ == '__main__':
    main()