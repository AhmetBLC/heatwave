"""Şekil dili: FIG_LANG=en ortam değişkeniyle şekiller İngilizce etiketlerle figures/en/ klasörüne yazılır.

Kullanım (her betiğin save() fonksiyonunda):
    from src.figlang import localize, fig_dir
    localize(fig); d = fig_dir(ROOT)

FIG_LANG ayarlı değilse (varsayılan "tr") hiçbir şey değişmez; şekiller figures/ klasörüne Türkçe yazılır.
"""
from __future__ import annotations

import os
import re

LANG = os.environ.get("FIG_LANG", "tr").strip().lower()

# Tam eşleşmeler (metnin tamamı)
EXACT = {
    # öznitelik aileleri (06_analysis.FAMILY_TR)
    "Bugünkü sıcaklık fazlası (Tmax − eşik)": "Today's temperature excess (Tmax − threshold)",
    "Bugün eşik aşıldı mı": "Threshold exceeded today",
    "Ardışık aşım günü": "Consecutive exceedance days",
    "Son 3 günde aşım sayısı": "Exceedances in last 3 days",
    "Son 7 günde aşım sayısı": "Exceedances in last 7 days",
    "Günlük sıcaklık farkı": "Diurnal temperature range",
    "Çiy noktası": "Dew point",
    "Bağıl nem (ort.)": "Relative humidity (mean)",
    "Bağıl nem (min.)": "Relative humidity (min.)",
    "Buhar basıncı açığı": "Vapour pressure deficit",
    "Yüzey sıcaklığı": "Skin temperature",
    "Yüzey basıncı": "Surface pressure",
    "Rüzgâr hızı (ort.)": "Wind speed (mean)",
    "Rüzgâr hızı (maks.)": "Wind speed (max.)",
    "Güneş radyasyonu": "Solar radiation",
    "Toprak nemi 0–7 cm": "Soil moisture 0–7 cm",
    "Toprak nemi 7–28 cm": "Soil moisture 7–28 cm",
    "Yağış toplamı (7–30 gün)": "Precipitation total (7–30 days)",
    "Son yağıştan bu yana gün": "Days since last rain",
    "Son dalgadan bu yana gün": "Days since last heatwave",
    "Mevsim (yılın günü)": "Season (day of year)",
    "Enlem": "Latitude", "Boylam": "Longitude",
    "Z500 (il hücresi)": "Z500 (provincial cell)", "Z850 (il hücresi)": "Z850 (provincial cell)",
    "T500 (il hücresi)": "T500 (provincial cell)", "T850 (il hücresi)": "T850 (provincial cell)",
    "500–850 hPa kalınlığı": "500–850 hPa thickness",
    "Z500 Güneydoğu Anadolu": "Z500 Southeastern Anatolia", "Z500 Orta Anadolu": "Z500 Central Anatolia",
    "Z500 Doğu Akdeniz": "Z500 Eastern Mediterranean", "Z500 İran": "Z500 Iran", "Z500 Karadeniz": "Z500 Black Sea",
    "T850 Güneydoğu Anadolu": "T850 Southeastern Anatolia", "T850 Orta Anadolu": "T850 Central Anatolia",
    "T850 Doğu Akdeniz": "T850 Eastern Mediterranean", "T850 İran": "T850 Iran", "T850 Karadeniz": "T850 Black Sea",
    "Z500 batı–doğu farkı": "Z500 west–east gradient",
    # kalibrasyon
    "Sınıf ağırlıklı + Platt": "Class-weighted + Platt", "Sınıf ağırlıklı": "Class-weighted", "Ağırlıksız": "Unweighted",
    "Tahmin edilen olasılık": "Forecast probability", "Gözlenen sıklık": "Observed frequency",
    # SHAP
    "Ortalama |SHAP| (log-odds)": "Mean |SHAP| (log-odds)",
    "Orta Anadolu Z500 anomalisi, bugün (gpm)": "Central Anatolia Z500 anomaly, today (gpm)",
    "SHAP katkısı (log-odds)": "SHAP contribution (log-odds)",
    # model etiketleri
    "LR, yalnız yerel": "LR, local only", "LR, yerel + büyük ölçekli": "LR, local + large-scale",
    "LightGBM, yerel + büyük ölçekli": "LightGBM, local + large-scale",
    # eğilim
    "Olay / il / yıl": "Events / province / year",
    # haritalar
    "Boylam (°D)": "Longitude (°E)", "Enlem (°K)": "Latitude (°N)", "Yükselti (m)": "Elevation (m)",
    "GDA": "SE Anatolia", "Orta Anadolu": "Central Anatolia", "Doğu Akdeniz": "Eastern Mediterranean", "İran": "Iran",
    "Karadeniz–Kafkasya": "Black Sea–Caucasus", "Orta Anadolu (çakışmasız)": "Central Anatolia (non-overlapping)",
    "Z500 anomalisi (gpm)": "Z500 anomaly (gpm)",
    # grup önemi
    "Sıcaklık durumu": "Temperature state", "Sıcaklık durumu (yerel)": "Temperature state",
    "Z500 (büyük ölçekli)": "Z500 (large-scale)",
    "Yüzey basıncı, rüzgâr, radyasyon": "Surface pressure, wind, radiation",
    "Yüzey basıncı, rüzgâr, radyasyon (yerel)": "Surface pressure, wind, radiation",
    "VPD ve bağıl nem (sıcaklığa bağlı)": "VPD and relative humidity (temperature-dependent)",
    "T500/T850 ve kalınlık (büyük ölçekli)": "T500/T850 and thickness (large-scale)",
    "Nem içeriği (çiy noktası)": "Moisture content (dew point)",
    "Nem içeriği (çiy noktası, özgül nem)": "Moisture content (dew point, specific humidity)",
    "Nem ve kuruluk (yerel)": "Moisture and dryness",
    "Toprak nemi ve yağış": "Soil moisture and precipitation", "Mevsim ve konum": "Season and location", "Diğer": "Other",
    "Grup karıştırıldığında PR-AUC'deki göreli düşüş": "Relative drop in PR-AUC when the group is shuffled",
    "Tahmin ufku": "Lead time",
    # sağlamlık
    "Ana kurgu": "Main setup",
    "Z500/T850 eğilimi çıkarılmış (eğitim dönemi eğilimi)": "Z500/T850 detrended (training-period trend)",
    "Z500/T850 eğilimi çıkarılmış (önceki 5 sezon)": "Z500/T850 detrended (previous 5 seasons)",
    "Yerel sete yıl ve geçmiş bölgesel sıcaklık eklenmiş": "Year and past regional temperature added to local set",
    "Çakışmasız Orta Anadolu kutusu": "Non-overlapping Central Anatolia box",
    "Yalnız t gününde aşım olmayan örnekler": "Only samples with no exceedance on day t",
    "Alternatif bölünme (test 2011–2016)": "Alternative split (test 2011–2016)",
    "Eşik: 95. yüzdelik": "Threshold: 95th percentile",
    "Süre: en az 2 gün": "Duration: at least 2 days", "Süre: en az 4 gün": "Duration: at least 4 days",
    "PR-AUC farkı: tam − yerel (LR)": "PR-AUC difference: full − local (LR)",
}

# Metin içinde geçen parçalar (sırayla uygulanır)
SUB = [
    (r"Başlangıç günü \(gün 0\)", "Onset day (day 0)"),
    (r"\b1 gün önce\b(?!den)", "1 day before"),
    (r"(\d+) gün önce\b(?!den)", r"\1 days before"),
    (r"(\d+) gün önceden", r"\1 days ahead"),
    (r"büyük ölçekli payı", "large-scale share"),
    (r"\b1 gün\b", "1 day"),
    (r"(\d+) gün\b", r"\1 days"),
    (r"(?<=\d),(?=\d)", "."),                 # ondalık virgül -> nokta
    (r"%(\d+(?:\.\d+)?)", r"\1%"),            # %45 -> 45%
]


def tr(s: str) -> str:
    if LANG != "en" or not s:
        return s
    if s in EXACT:
        return EXACT[s]
    for pat, rep in SUB:
        s = re.sub(pat, rep, s)
    return EXACT.get(s, s)


def fig_dir(root):
    d = root / "figures" / "en" if LANG == "en" else root / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def panel_labels(fig):
    """Birden fazla ana paneli olan şekillerde panellere (a), (b), ... harfi ekler (renk çubukları ve iç haritalar hariç)."""
    axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>" and ax.axison and ax.get_visible()]
    if len(axes) < 2:
        return
    area = {ax: ax.get_position().width * ax.get_position().height for ax in axes}
    big = max(area.values())
    main = [ax for ax in axes if area[ax] >= 0.25 * big and ax.get_position().height > 0.12]
    if len(main) < 2:
        return
    main.sort(key=lambda ax: (-round((ax.get_position().y0 + ax.get_position().y1) / 2, 1), ax.get_position().x0))
    for k, ax in enumerate(main):
        lab = f"({chr(97 + k)})"
        t = ax.get_title(loc="left")
        if t:
            if not t.startswith("("):
                ax.set_title(f"{lab} {t}", loc="left")
        elif ax.get_title():
            ax.set_title(f"{lab} {ax.get_title()}")
        else:
            ax.set_title(lab, loc="left", fontweight="bold")


def localize(fig):
    """Panel harflerini ekler; FIG_LANG=en ise şekildeki tüm metinleri ve eksen etiketlerini İngilizceye çevirir."""
    panel_labels(fig)
    if LANG != "en":
        return
    import matplotlib.text as mtext
    fig.canvas.draw()
    for ax in fig.axes:
        lims = (ax.get_xlim(), ax.get_ylim())
        for axis in (ax.xaxis, ax.yaxis):
            locs = axis.get_majorticklocs()
            labels = [t.get_text() for t in axis.get_majorticklabels()]
            if len(labels) == len(locs) and any(labels):
                axis.set_ticks(locs)
                axis.set_ticklabels([tr(l) for l in labels])
        ax.set_xlim(lims[0]); ax.set_ylim(lims[1])
    for t in fig.findobj(mtext.Text):
        txt = t.get_text()
        new = tr(txt)
        if new != txt:
            t.set_text(new)
