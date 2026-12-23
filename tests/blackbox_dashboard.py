"""Pengujian black-box dashboard (Playwright).

Jalankan saat dashboard aktif di localhost:8501.

Hasil: output/reports/tabel_blackbox.csv dan foto menu di
output/plots/skripsi/.
Skenario 8 memakai tests/data_uji.csv yang dibuat oleh uji_data_uji.py.
Bawaan memakai Chromium dari Playwright. Untuk Edge atau Chrome yang sudah
terpasang, isi variabel lingkungan PLAYWRIGHT_CHANNEL dengan msedge atau
chrome.
"""
import csv
import os
import sys
import tempfile

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
SHOT = "output/plots/skripsi"
TMP = tempfile.mkdtemp()
WIDTH = 960
results = []


def check(no, skenario, harapan, ok):
    results.append({
        "No": no,
        "Skenario": skenario,
        "Hasil yang diharapkan": harapan,
        "Status": "Berhasil" if ok else "Gagal",
    })
    print(no, "OK" if ok else "GAGAL", skenario)


def visible(page, text, timeout=30000):
    try:
        page.get_by_text(text).first.wait_for(timeout=timeout)
        return True
    except Exception:
        return False


def set_number(page, label, value):
    box = page.get_by_label(label, exact=True)
    box.fill(str(value))
    box.press("Tab")


def choose(page, label, option):
    page.get_by_label(label, exact=False).first.click()
    page.get_by_role("option", name=option, exact=True).click()


def open_tab(page, name):
    page.get_by_role("tab", name=name).click()
    page.wait_for_timeout(1500)


def photo(page, name, start='[role="tablist"]'):
    # Grafik dimuat setelah teks, sehingga ditunggu sampai tanda memuatnya
    # hilang
    page.wait_for_function(
        "!document.querySelector('[data-testid=stSkeleton], "
        "[data-testid=stStatusWidget]')"
    )
    # Tinggi jendela mengikuti isi menu agar tidak ada bagian yang terpotong
    main = page.get_by_test_id("stMainBlockContainer")
    page.mouse.move(0, 0)
    page.evaluate("document.activeElement.blur()")
    page.set_viewport_size({
        "width": WIDTH, "height": int(main.bounding_box()["height"]) + 40
    })
    page.wait_for_timeout(1500)
    # Ruang kosong di atas dan di bawah isi tidak ikut difoto
    box = main.bounding_box()
    top = page.locator(start).bounding_box()["y"] - 12
    bottom = (
        box["y"]
        + box["height"]
        - main.evaluate("e => parseFloat(getComputedStyle(e).paddingBottom)")
        + 12
    )
    page.screenshot(
        path=f"{SHOT}/{name}.png",
        clip={"x": 0, "y": top, "width": WIDTH, "height": bottom - top},
    )
    page.set_viewport_size({"width": WIDTH, "height": 900})


with sync_playwright() as p:
    browser = p.chromium.launch(
        headless=True, channel=os.environ.get("PLAYWRIGHT_CHANNEL")
    )
    page = browser.new_page(
        viewport={"width": WIDTH, "height": 900},
        device_scale_factor=2,
        locale="id-ID",
    )
    page.goto(URL)

    # Menu baru tampil setelah model selesai dimuat, sedangkan judul tampil
    # lebih dulu
    page.get_by_role("tab").first.wait_for(timeout=60000)
    ok = (
        visible(page, "Dashboard Evaluasi Risiko Studi Mahasiswa")
        and page.get_by_role("tab").count() == 4
    )
    check(
        1,
        "Membuka dashboard",
        "Judul dan 4 menu (Ringkasan, Analisis individual, Analisis global, "
        "Analisis batch) tampil",
        ok,
    )
    page.wait_for_timeout(2000)
    photo(page, "4_dashboard_ringkasan", start=".kepala")

    open_tab(page, "Analisis individual")
    page.get_by_role("button", name="Analisis mahasiswa").click()
    ok = visible(page, "Probabilitas keluar") and visible(page, "(aman)", 5000)
    check(
        2,
        "Analisis individual dengan data mahasiswa berprestasi baik (6 dari "
        "6 MK lulus, IP 3,00, biaya kuliah tepat waktu)",
        "Status aman dan probabilitas keluar tampil",
        ok,
    )

    set_number(page, "MK lulus smt 1", 9)
    page.get_by_role("button", name="Analisis mahasiswa").click()
    ok = visible(page, "tidak boleh lebih banyak", 15000)
    check(
        3,
        "Mengisi MK lulus (9) lebih banyak dari MK diambil (6)",
        "Muncul pesan kesalahan dan prediksi tidak dijalankan",
        ok,
    )

    # Muat ulang halaman supaya pesan kesalahan tidak ikut terfoto
    page.reload()
    open_tab(page, "Analisis individual")
    set_number(page, "MK lulus smt 1", 2)
    set_number(page, "MK lulus smt 2", 0)
    set_number(page, "IP smt 2", 0)
    choose(page, "Biaya kuliah tepat waktu", "Tidak")
    photo(page, "4_dashboard_individual_form")
    page.get_by_role("button", name="Analisis mahasiswa").click()
    ok = (
        visible(page, "(risiko tinggi)")
        and visible(page, "Rekomendasi tindak lanjut", 10000)
    )
    check(
        4,
        "Analisis individual dengan data berisiko (2 dan 0 MK lulus, IP smt "
        "2 = 0, biaya kuliah tidak tepat waktu)",
        "Status risiko tinggi, grafik faktor penentu, dan rekomendasi tindak "
        "lanjut tampil",
        ok,
    )
    page.wait_for_timeout(1500)
    photo(page, "4_dashboard_individual_hasil", start=".hasil")

    open_tab(page, "Analisis global")
    ok = visible(page, "Arah pengaruh fitur utama")
    check(
        5,
        "Membuka menu Analisis global",
        "Grafik 10 fitur terpenting dan arah pengaruh fitur tampil",
        ok,
    )
    page.wait_for_timeout(2000)
    photo(page, "4_dashboard_global")

    open_tab(page, "Analisis batch")
    with page.expect_download() as dl:
        page.get_by_role("button", name="template", exact=False).first.click()
    template = f"{TMP}/template_uji.csv"
    dl.value.save_as(template)
    page.locator("input[type=file]").set_input_files(template)
    ok = visible(page, "Perlu diwaspadai")
    check(
        6,
        "Mengunduh template CSV lalu mengunggahnya kembali",
        "Tabel hasil prediksi, jumlah mahasiswa yang perlu diwaspadai, dan "
        "rekomendasi utama tampil",
        ok,
    )

    wrong = f"{TMP}/csv_salah.csv"
    with open(wrong, "w") as f:
        f.write("nama,umur\nA,20\n")
    page.locator("input[type=file]").set_input_files(wrong)
    ok = visible(page, "Format CSV belum sesuai", 15000)
    check(
        7,
        "Mengunggah CSV yang kolomnya tidak sesuai template",
        "Muncul pesan format CSV belum sesuai",
        ok,
    )

    page.locator("input[type=file]").set_input_files("tests/data_uji.csv")
    ok = (
        visible(page, "Faktor risiko utama", 60000)
        and page.locator(".angka .besar", has_text="726").count() == 1
    )
    check(
        8,
        "Mengunggah CSV berisi 726 data uji",
        "Jumlah data, grafik tingkat risiko, grafik faktor risiko utama, dan "
        "daftar prioritas pemantauan tampil",
        ok,
    )
    page.wait_for_timeout(2000)
    photo(page, "4_dashboard_batch")

    # Hasil disimpan sebelum peramban ditutup karena menutup Edge dapat memakan
    # waktu
    with open(
        "output/reports/tabel_blackbox.csv", "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    browser.close()
