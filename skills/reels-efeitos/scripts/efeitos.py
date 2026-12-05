#!/usr/bin/env python3
"""Motor de efeitos de edição para Reels/Stories (9:16).

Uso:
  python efeitos.py listar
  python efeitos.py <efeito> entrada.mp4 saida.mp4 [--texto "..."] [--itens "a|b|c"]
                    [--inicio 0] [--fim 999] [--cor "#ff5a1f"] [--imagem img.png] [--ativo 3]

Requer: ffmpeg, opencv-python, numpy, pillow. Efeitos com recorte de pessoa
usam onnxruntime + modelo u2net_human_seg (baixado do GitHub na primeira vez).
"""
import argparse, math, os, random, subprocess, sys, tempfile, urllib.request
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ---------------------------------------------------------------- utilidades
FONTES = {
    "sans": ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/arial.ttf"],
    "bold": ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/arialbd.ttf"],
    "cond": ["/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf", "C:/Windows/Fonts/impact.ttf"],
    "serif": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/System/Library/Fonts/Times.ttc", "C:/Windows/Fonts/timesbd.ttf"],
    "serif_it": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf", "C:/Windows/Fonts/timesi.ttf"],
    "mono": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "C:/Windows/Fonts/consolab.ttf"],
}
_fcache = {}
def fonte(tam, tipo="bold"):
    k = (tam, tipo)
    if k not in _fcache:
        for p in FONTES.get(tipo, FONTES["bold"]):
            if os.path.exists(p):
                _fcache[k] = ImageFont.truetype(p, int(tam)); break
        else:
            _fcache[k] = ImageFont.load_default()
    return _fcache[k]

def hex2rgb(h):
    h = h.lstrip("#"); return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease_out(x): x = clamp(x); return 1 - (1 - x) ** 3
def ease_io(x): x = clamp(x); return 3 * x * x - 2 * x * x * x
def pop(x):  # entra com leve overshoot
    x = clamp(x); return 1 + 2.7 * (x - 1) ** 3 + 1.7 * (x - 1) ** 2

def to_pil(bgr): return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
def to_bgr(pil): return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)

def camada(w, h): return Image.new("RGBA", (w, h), (0, 0, 0, 0))

def sobrepor(bgr, layer):
    base = to_pil(bgr); base.alpha_composite(layer); return to_bgr(base)

def texto_c(d, xy, txt, f, cor, ancora="mm", sombra=False, contorno=0, cor_cont=(0, 0, 0)):
    if sombra:
        d.text((xy[0] + 3, xy[1] + 4), txt, font=f, fill=(0, 0, 0, 140), anchor=ancora)
    d.text(xy, txt, font=f, fill=cor, anchor=ancora, stroke_width=contorno, stroke_fill=cor_cont)

def ajustar_fonte(txt, larg_max, tam_ini, tipo="bold"):
    tam = tam_ini
    while tam > 10:
        f = fonte(tam, tipo)
        if f.getbbox(txt)[2] <= larg_max: return f
        tam -= 4
    return fonte(tam, tipo)

def compor_atras(frame, layer, mask):
    """Coloca `layer` (RGBA) ATRÁS da pessoa: fundo+layer, depois pessoa por cima."""
    com = sobrepor(frame, layer)
    m = mask[..., None]
    return (frame * m + com * (1 - m)).astype(np.uint8)

def cartao(d, box, raio=22, cor=(255, 255, 255, 240), borda=None):
    d.rounded_rectangle(box, raio, fill=cor, outline=borda, width=3 if borda else 0)

# ---------------------------------------------------------------- segmentação
MODELO_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx"
_sess = None
def _sessao():
    global _sess
    if _sess is None:
        import onnxruntime as ort
        p = os.path.expanduser("~/.cache/reels-efeitos/u2net_human_seg.onnx")
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            print("baixando modelo de recorte (~170 MB, só na 1ª vez)...", file=sys.stderr)
            urllib.request.urlretrieve(MODELO_URL, p)
        _sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    return _sess

def mascara(frame):
    s = _sessao(); h, w = frame.shape[:2]
    x = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (320, 320)).astype(np.float32) / 255.0
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    out = s.run(None, {s.get_inputs()[0].name: x})[0][0, 0]
    out = (out - out.min()) / (out.max() - out.min() + 1e-6)
    m = cv2.resize(out, (w, h))
    m = np.clip((m - 0.35) / 0.3, 0, 1)
    return cv2.GaussianBlur(m, (5, 5), 0).astype(np.float32)

def rosto(frame, m=None):
    """Caixa do rosto (x, y, w, h) estimada pelo topo da silhueta recortada."""
    h, w = frame.shape[:2]
    if m is None: m = mascara(frame)
    linhas = np.where((m > .5).sum(1) > w * .02)[0]
    if len(linhas) == 0: return (w // 3, h // 4, w // 3, w // 3)
    y0 = linhas[0]; fw = int(w * .3); faixa = m[y0:y0 + fw] > .5
    xs = np.where(faixa.any(0))[0]; cx = int(xs.mean()) if len(xs) else w // 2
    return (cx - fw // 2, int(y0 + fw * .15), fw, int(fw * 1.15))

# ---------------------------------------------------------------- efeitos
# assinatura: fx(frame, ctx) -> frame. ctx: t (s desde início do efeito), d (duração),
# p (0..1), i (índice do quadro), m (máscara ou None), a (args), w, h, hist (quadros anteriores)
EFEITOS = {}
def efeito(nome, precisa_mascara=False, desc=""):
    def deco(fn):
        EFEITOS[nome] = (fn, precisa_mascara, desc); return fn
    return deco

@efeito("texto-atras", True, "Texto gigante atrás da pessoa (EDIT IA / PALAVRAS)")
def fx_texto_atras(fr, c):
    w, h = c.w, c.h; txt = c.a.texto or "EDIT IA"
    L = camada(w, h); d = ImageDraw.Draw(L)
    f = ajustar_fonte(txt, int(w * 0.92), int(w * 0.32), "cond")
    y = int(h * 0.30) + int((1 - ease_out(c.p * 4)) * h * 0.05)
    cor = hex2rgb(c.a.cor or "#ff4d4d")
    glow = camada(w, h); ImageDraw.Draw(glow).text((w // 2, y), txt, font=f, fill=cor + (255,), anchor="mm")
    glow = glow.filter(ImageFilter.GaussianBlur(18))
    L.alpha_composite(glow); texto_c(d, (w // 2, y), txt, f, (255, 225, 225, 255))
    L.putalpha(L.getchannel("A").point(lambda v: int(v * ease_out(c.p * 3))))
    return compor_atras(fr, L, c.m)

@efeito("holofote", True, "Fundo escurece, luz no rosto e nome atrás da cabeça")
def fx_holofote(fr, c):
    w, h = c.w, c.h; x, y, fw, fh = rosto(fr, c.m)
    k = ease_out(c.p * 3)
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - (x + fw / 2)) ** 2 + ((yy - (y + fh / 2)) * 0.7) ** 2)
    luz = np.clip(1.15 - r / (w * 0.75), 0.18, 1.0)[..., None]
    esc = (fr * (1 - k + k * luz)).astype(np.uint8)
    L = camada(w, h); d = ImageDraw.Draw(L)
    txt = c.a.texto or "SEU NOME"; f = ajustar_fonte(txt, int(w * 0.9), int(w * 0.22), "serif")
    texto_c(d, (w // 2, int(y + fh * 0.1)), txt, f, (255, 240, 220, int(230 * k)))
    out = compor_atras(esc, L, c.m)
    return out

@efeito("checklist", False, "Painel 'O Claude está editando' marcando itens sozinho")
def fx_checklist(fr, c):
    w, h = c.w, c.h; itens = (c.a.itens or "Achou o seu rosto|Recortou você do fundo|Pôs o texto atrás de você|Corrigiu a cor|Renderizou em Full HD").split("|")
    titulo = c.a.texto or "O Claude está editando seu vídeo"
    L = camada(w, h); d = ImageDraw.Draw(L)
    bx0, by0 = int(w * .05), int(h * .52); lh = int(h * .045)
    bx1, by1 = w - bx0, by0 + int(h * .06) + lh * len(itens)
    ent = ease_out(c.p * 5); off = int((1 - ent) * 60)
    cartao(d, (bx0, by0 + off, bx1, by1 + off), 24, (25, 22, 20, int(225 * ent)))
    ft, fi = fonte(int(w * .036), "bold"), fonte(int(w * .034), "sans")
    feitos = int(c.p * (len(itens) + 0.5))
    d.text((bx0 + 24, by0 + off + 22), "✳ " + titulo, font=ft, fill=(255, 255, 255, int(255 * ent)))
    d.text((bx1 - 24, by0 + off + 22), f"{min(feitos,len(itens))} de {len(itens)}", font=fonte(int(w*.028),"mono"), fill=(170,170,170,int(255*ent)), anchor="ra")
    for k, it in enumerate(itens):
        yy = by0 + off + int(h * .06) + k * lh + lh // 2; cx = bx0 + 40; r = int(lh * .3)
        if k < feitos:
            d.ellipse((cx - r, yy - r, cx + r, yy + r), fill=(52, 199, 89, 255))
            d.line((cx - r * .5, yy, cx - r * .1, yy + r * .45, cx + r * .55, yy - r * .4), fill="white", width=4)
            cor = (255, 255, 255, int(255 * ent))
        else:
            d.ellipse((cx - r, yy - r, cx + r, yy + r), outline=(150, 150, 150, 255), width=3); cor = (150, 150, 150, int(255 * ent))
        d.text((cx + r + 18, yy), it, font=fi, fill=cor, anchor="lm")
    return sobrepor(fr, L)

@efeito("tela-dividida", False, "Gráfico/imagem em cima e vídeo embaixo")
def fx_tela_dividida(fr, c):
    w, h = c.w, c.h; topo = int(h * .48)
    base = np.full_like(fr, 240)
    if c.a.imagem and os.path.exists(c.a.imagem):
        im = cv2.imread(c.a.imagem); base[:topo] = cv2.resize(im, (w, topo))
    else:
        base[:topo] = to_bgr(_grafico(w, topo, c.p, c.a))
    v = cv2.resize(fr, (int(w * .92), int(h * .92 * (h - topo) / h)))
    v = v[: h - topo - 20]
    y0 = topo + 10; x0 = (w - v.shape[1]) // 2
    base[y0:y0 + v.shape[0], x0:x0 + v.shape[1]] = v
    return base

def _grafico(w, h, p, a):
    itens = (a.itens or "Papel:2300|Duelo:512|1 vez só:363|Ao vivo:302|3D:141|Alma:55|Placa:43").split("|")
    dados = [(s.split(":")[0], float(s.split(":")[1])) for s in itens]
    L = Image.new("RGBA", (w, h), (244, 238, 228, 255)); d = ImageDraw.Draw(L)
    d.text((30, 24), a.texto or "Meus Reels mais vistos", font=fonte(int(w * .07), "bold"), fill=(20, 20, 20))
    mx = max(v for _, v in dados); n = len(dados); bw = (w - 80) / n
    for k, (nm, v) in enumerate(dados):
        pk = ease_out(p * 2.2 - k * .12); bh = (h - 170) * v / mx * pk
        x0 = 50 + k * bw + bw * .15; y1 = h - 50
        cor = (240, 180, 50) if k == 0 else (210, 60, 40)
        d.rectangle((x0, y1 - bh, x0 + bw * .7, y1), fill=cor)
        d.text((x0 + bw * .35, y1 + 8), nm, font=fonte(int(w * .025), "sans"), fill=(60, 60, 60), anchor="ma")
        if pk > .3:
            d.text((x0 + bw * .35, y1 - bh - 6), f"{v:g} mil", font=fonte(int(w * .026), "bold"), fill=(20, 20, 20), anchor="md")
    return L

@efeito("grafico", False, "Gráfico de barras animado em tela cheia")
def fx_grafico(fr, c):
    return to_bgr(_grafico(c.w, c.h, c.p, c.a))

@efeito("lista-lateral", False, "Lista 'Neste vídeo' com item ativo destacado (use --ativo ou avança sozinho)")
def fx_lista(fr, c):
    w, h = c.w, c.h; itens = (c.a.itens or "Cursor|Clones fantasma|Relógio|Teclado|Órbita|Retrato de código|Mural|Zoom na letra").split("|")
    ativo = (c.a.ativo - 1) if c.a.ativo else min(len(itens) - 1, int(c.p * len(itens)))
    L = camada(w, h); d = ImageDraw.Draw(L)
    x0, y0 = int(w * .66), int(h * .12); lh = int(h * .022); fw = int(w * .31)
    cartao(d, (x0, y0, x0 + fw, y0 + lh * (len(itens) + 3)), 8, (10, 10, 10, 220), (240, 190, 40, 255))
    fm = fonte(int(lh * .7), "mono")
    d.text((x0 + 10, y0 + 8), "NESTE VÍDEO", font=fm, fill=(240, 190, 40))
    d.text((x0 + fw - 10, y0 + 8), f"{ativo+1:02d}/{len(itens):02d}", font=fm, fill=(240, 190, 40), anchor="ra")
    for k, it in enumerate(itens):
        yy = y0 + lh * (k + 2)
        if k == ativo:
            d.rectangle((x0 + 6, yy - 2, x0 + fw - 6, yy + lh - 2), fill=(255, 255, 255))
            d.text((x0 + 12, yy), f"{k+1:02d} {it}", font=fonte(int(lh * .72), "bold"), fill=(0, 0, 0))
        else:
            d.text((x0 + 12, yy), f"{k+1:02d} {it}", font=fonte(int(lh * .72), "sans"), fill=(255, 255, 255, 230 if k < ativo else 130))
    return sobrepor(fr, L)

@efeito("legenda", False, "Legenda palavra-a-palavra com destaque (karaokê)")
def fx_legenda(fr, c):
    w, h = c.w, c.h; pal = (c.a.texto or "se você quer o que já tem").split()
    k = min(len(pal) - 1, int(c.p * len(pal)))
    ini = max(0, k - 2); trecho = pal[ini:k + 1]
    L = camada(w, h); d = ImageDraw.Draw(L); f = fonte(int(w * .075), "bold")
    txt = " ".join(trecho); x = (w - f.getbbox(txt)[2]) // 2; y = int(h * .68)
    for j, p in enumerate(trecho):
        cor = (255, 255, 255, 255) if ini + j == k else (255, 255, 255, 150)
        if ini + j == k:
            s = max(.6, pop((c.p * len(pal) - k) * 3)); fz = fonte(int(w * .075 * s), "bold")
            d.text((x, y), p, font=fz, fill=cor, anchor="ls", stroke_width=3, stroke_fill=(0, 0, 0))
        else:
            d.text((x, y), p, font=f, fill=cor, anchor="ls", stroke_width=3, stroke_fill=(0, 0, 0))
        x += f.getbbox(p + " ")[2]
    return sobrepor(fr, L)

@efeito("clones-fantasma", True, "Cópias translúcidas atrasadas da pessoa nas laterais")
def fx_clones(fr, c):
    out = fr.copy(); w = c.w
    for k, (dx, atraso, alfa) in enumerate([(-.28, 6, .55), (.28, 12, .55), (-.5, 18, .3), (.5, 24, .3)]):
        src, m = c.hist(atraso)
        if src is None: continue
        M = np.float32([[.85, 0, w * dx + w * .075], [0, .85, c.h * .1]])
        s = cv2.warpAffine(src, M, (w, c.h)); mm = cv2.warpAffine(m, M, (w, c.h))[..., None] * alfa * ease_out(c.p * 4)
        out = (s * mm + out * (1 - mm)).astype(np.uint8)
    mm = c.m[..., None]; return (fr * mm + out * (1 - mm)).astype(np.uint8)

@efeito("relogio", True, "Mostrador de relógio girando atrás da pessoa")
def fx_relogio(fr, c):
    w, h = c.w, c.h; x, y, fw, fh = rosto(fr, c.m); cx, cy = x + fw // 2, y + fh // 2
    base = fr.copy(); base[:] = (235, 235, 238)
    L = camada(w, h); d = ImageDraw.Draw(L); R = int(w * .42)
    d.ellipse((cx - R, cy - R, cx + R, cy + R), outline=(30, 30, 60, 255), width=6)
    rot = c.t * 40
    for n in range(12):
        ang = math.radians(n * 30 + rot - 90)
        d.text((cx + math.cos(ang) * R * .82, cy + math.sin(ang) * R * .82), str(n or 12), font=fonte(int(w * .06), "serif"), fill=(20, 20, 60), anchor="mm")
    ang = math.radians(c.t * 220 - 90)
    d.line((cx, cy, cx + math.cos(ang) * R * .95, cy + math.sin(ang) * R * .95), fill=(200, 40, 40), width=5)
    bg = sobrepor(base, L); mm = c.m[..., None]
    return (fr * mm + bg * (1 - mm)).astype(np.uint8)

@efeito("teclado", False, "Teclado do iPhone digitando o texto na tela")
def fx_teclado(fr, c):
    w, h = c.w, c.h; txt = c.a.texto or "Teclado do celular"
    n = int(len(txt) * clamp(c.p * 1.3)); L = camada(w, h); d = ImageDraw.Draw(L)
    y0 = int(h * .58); cartao(d, (20, y0, w - 20, y0 + int(h * .07)), 18, (255, 255, 255, 235))
    d.text((44, y0 + int(h * .035)), txt[:n] + ("|" if c.i % 20 < 10 else ""), font=fonte(int(w * .045), "sans"), fill=(0, 0, 0), anchor="lm")
    ky = y0 + int(h * .09); kh = int(h * .042); cartao(d, (0, ky, w, ky + kh * 4 + 30), 0, (210, 212, 218, 240))
    rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]; atual = txt[n - 1].lower() if n else ""
    for r, row in enumerate(rows):
        kw = (w - 20) / 10; xo = 10 + (10 - len(row)) * kw / 2
        for j, ch in enumerate(row):
            bx = xo + j * kw; by = ky + 10 + r * kh
            on = ch == atual
            d.rounded_rectangle((bx + 3, by, bx + kw - 3, by + kh - 8), 8, fill=(255, 255, 255) if not on else (120, 120, 130))
            d.text((bx + kw / 2, by + kh / 2 - 4), ch, font=fonte(int(kh * .45), "sans"), fill=(0, 0, 0), anchor="mm")
    d.rounded_rectangle((w * .25, ky + 10 + 3 * kh, w * .75, ky + 4 * kh), 8, fill=(255, 255, 255))
    d.text((w / 2, ky + 3.5 * kh + 5), "espaço", font=fonte(int(kh * .35), "sans"), fill=(0, 0, 0), anchor="mm")
    return sobrepor(fr, L)

@efeito("orbita", True, "Texto em anel orbitando a pessoa (frente embaixo, atrás em cima)")
def fx_orbita(fr, c):
    w, h = c.w, c.h; x, y, fw, fh = rosto(fr, c.m); cx, cy = x + fw / 2, y + fh * 1.6
    txt = ((c.a.texto or "ÓRBITA") + " · ") * 4
    atras, frente = camada(w, h), camada(w, h)
    f = fonte(int(w * .07), "serif"); R = w * .42
    for k, ch in enumerate(txt):
        ang = k / len(txt) * 2 * math.pi + c.t * 1.2
        px, py = cx + math.cos(ang) * R, cy + math.sin(ang) * R * .25
        tgt = frente if math.sin(ang) > 0 else atras
        g = Image.new("RGBA", (80, 80)); ImageDraw.Draw(g).text((40, 40), ch, font=f, fill=(235, 205, 140, 255), anchor="mm")
        tgt.alpha_composite(g, (int(px - 40), int(py - 40)))
    out = compor_atras(fr, atras, c.m); return sobrepor(out, frente)

@efeito("retrato-codigo", True, "Pessoa vira retrato ASCII/código")
def fx_ascii(fr, c):
    w, h = c.w, c.h; cel = max(6, w // 70); chars = " .:-=+*#%@"
    g = cv2.equalizeHist(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    sg = cv2.resize(g, (w // cel, h // (cel * 2) * 1)); sm = cv2.resize(c.m, sg.shape[::-1])
    L = Image.new("RGBA", (w, h), (5, 10, 30, 255)); d = ImageDraw.Draw(L); f = fonte(int(cel * 1.6), "mono")
    for yy in range(sg.shape[0]):
        for xx in range(sg.shape[1]):
            if sm[yy, xx] < .4: ch, cor = random.choice("01{}<>;"), (40, 60, 120)
            else:
                v = int(sg[yy, xx]); ch = chars[max(2, v * len(chars) // 256)]; cor = (90 + v // 2, 150 + v // 3, 255)
            d.text((xx * cel, yy * cel * 2), ch, font=f, fill=cor)
    out = to_bgr(L); k = ease_io(c.p * 3)
    return cv2.addWeighted(fr, 1 - k, out, k, 0)

@efeito("mural", True, "Mosaico de quadradinhos (mural de posts) formando a pessoa")
def fx_mural(fr, c):
    w, h = c.w, c.h; cel = max(8, w // 40)
    small = cv2.resize(fr, (w // cel, h // cel), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    grade = big.copy(); grade[::cel, :] = 15; grade[:, ::cel] = 15
    rng = np.random.default_rng(1); ordem = rng.random((h // cel + 1, w // cel + 1))
    vis = cv2.resize((ordem < c.p * 1.6).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)[..., None]
    return (grade * vis + fr * (1 - vis) * .25).astype(np.uint8)

@efeito("zoom-letra", False, "Zoom rápido que entra numa letra / punch-in")
def fx_zoom(fr, c):
    w, h = c.w, c.h; z = 1 + 1.6 * ease_io(c.p)
    M = cv2.getRotationMatrix2D((w / 2, h * .4), 0, z); out = cv2.warpAffine(fr, M, (w, h))
    if c.a.texto:
        L = camada(w, h); d = ImageDraw.Draw(L)
        f = fonte(int(w * .3 * z), "serif"); texto_c(d, (w / 2, h * .4), c.a.texto, f, (20, 20, 20, 255))
        bg = np.full_like(fr, 245); return sobrepor(bg, L)
    return out

@efeito("comentario", False, "Card de comentário do Instagram (CTA 'Comenta X')")
def fx_comentario(fr, c):
    w, h = c.w, c.h; pal = c.a.texto or "QUERO"; L = camada(w, h); d = ImageDraw.Draw(L)
    s = pop(c.p * 4); y = int(h * .1)
    cartao(d, (int(w * .06), y, int(w * .06 + w * .58 * s), y + int(h * .07)), 18, (255, 255, 255, 245))
    d.ellipse((w * .08, y + 14, w * .08 + 44, y + 58), fill=(60, 40, 30))
    d.text((w * .08 + 56, y + 14), "você · agora", font=fonte(int(w * .025), "sans"), fill=(120, 120, 120))
    d.text((w * .08 + 56, y + 40), pal + " pra ter acesso", font=fonte(int(w * .035), "bold"), fill=(30, 60, 200))
    d.text((w * .62, y + 36), "♥", font=fonte(int(w * .05), "sans"), fill=(230, 40, 60), anchor="mm")
    f = fonte(int(w * .065), "bold"); txt = f"Comenta {pal}"; bw = f.getbbox(txt)[2]
    if c.p > .25:
        d.rectangle(((w - bw) / 2 - 14, h * .52 - 40, (w + bw) / 2 + 14, h * .52 + 40), fill=(255, 255, 255))
        d.text((w / 2, h * .52), txt, font=f, fill=(0, 0, 0), anchor="mm")
    return sobrepor(fr, L)

@efeito("video-camadas", False, "Vídeo inclina em 3D e vira camada no espaço")
def fx_camadas(fr, c):
    w, h = c.w, c.h; k = ease_io(c.p); s = 1 - .45 * k; inc = .18 * k * w
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    cx, cy = w / 2, h / 2
    dst = np.float32([[cx - w * s / 2 + inc * .3, cy - h * s / 2 - inc * .2], [cx + w * s / 2, cy - h * s / 2 + inc * .2],
                      [cx + w * s / 2, cy + h * s / 2 - inc * .2], [cx - w * s / 2 + inc * .3, cy + h * s / 2 + inc * .2]])
    out = cv2.warpPerspective(fr, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(12, 12, 12))
    if c.a.texto:
        L = camada(w, h); texto_c(ImageDraw.Draw(L), (w * .35, h * .22), c.a.texto, fonte(int(w * .1), "serif"), (255, 255, 255, int(255 * k)))
        out = sobrepor(out, L)
    return out

@efeito("rabisco", True, "Fundo branco, pessoa recortada com contorno de caneta e rabiscos")
def fx_rabisco(fr, c):
    w, h = c.w, c.h; papel = np.full_like(fr, 242)
    cinza = cv2.cvtColor(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    mm = c.m[..., None]; out = (cinza * mm + papel * (1 - mm)).astype(np.uint8)
    bm = (c.m > .5).astype(np.uint8) * 255
    dil = cv2.dilate(bm, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cor = hex2rgb(c.a.cor or "#e0242c")[::-1]
    for cn in cnts:
        n = int(len(cn) * clamp(c.p * 2.5)); pts = cn[:n]
        jit = (np.sin(np.arange(len(pts))[:, None] * .3 + c.i * .7) * 3).astype(np.int32)
        if len(pts) > 1: cv2.polylines(out, [pts + jit[:, None, :]], False, cor, 4, cv2.LINE_AA)
    if c.a.texto:
        L = camada(w, h); texto_c(ImageDraw.Draw(L), (w * .3, h * .1), c.a.texto, fonte(int(w * .07), "serif_it"), (30, 30, 30, 255))
        out = sobrepor(out, L)
    return out

@efeito("corte-diagonal", False, "Transição com corte diagonal (precisa --imagem ou usa negativo)")
def fx_diagonal(fr, c):
    w, h = c.w, c.h; outro = cv2.resize(cv2.imread(c.a.imagem), (w, h)) if c.a.imagem else 255 - fr
    k = ease_io(c.p); yy, xx = np.mgrid[0:h, 0:w]
    lim = (xx + yy * .6) < k * (w + h * .6)
    out = np.where(lim[..., None], outro, fr)
    borda = np.abs((xx + yy * .6) - k * (w + h * .6)) < 4; out[borda] = (255, 255, 255)
    return out

@efeito("chuva-etiquetas", False, "Etiquetas caindo e quicando pela tela")
def fx_chuva(fr, c):
    w, h = c.w, c.h; itens = (c.a.itens or "Órbita|Corte diagonal|Capa de jornal|Relógio|Mural").split("|")
    L = camada(w, h); rng = random.Random(3)
    for k, it in enumerate(itens):
        t0 = k * .08; x = rng.uniform(.1, .6) * w; ang = rng.uniform(-25, 25)
        q = clamp((c.p - t0) * 3); y = -80 + (h * rng.uniform(.25, .5) + 80) * (1 - abs(math.cos(q * math.pi * 1.5)) * (1 - q))
        f = fonte(int(w * .04), "mono"); bw = f.getbbox(it)[2] + 30
        e = Image.new("RGBA", (bw, 60)); de = ImageDraw.Draw(e)
        de.rectangle((0, 0, bw, 59), fill=(255, 255, 255, 250), outline=(0, 0, 0), width=2)
        de.text((15, 30), it, font=f, fill=(0, 0, 0), anchor="lm")
        e = e.rotate(ang * (1 - q * .5), expand=True, resample=Image.BICUBIC)
        L.alpha_composite(e, (int(x), int(y)))
    return sobrepor(fr, L)

@efeito("rack-focus", True, "Foco migra do fundo para a pessoa (desfoque seletivo)")
def fx_rack(fr, c):
    k = ease_io(c.p); b1 = int(1 + 30 * k) | 1; b2 = int(1 + 30 * (1 - k)) | 1
    fundo = cv2.GaussianBlur(fr, (b1, b1), 0); pessoa = cv2.GaussianBlur(fr, (b2, b2), 0)
    mm = c.m[..., None]; return (pessoa * mm + fundo * (1 - mm)).astype(np.uint8)

@efeito("rosto-nota", True, "Rosto gravado como cédula (linhas de gravura azul)")
def fx_nota(fr, c):
    w, h = c.w, c.h; g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    yy, xx = np.mgrid[0:h, 0:w]; linhas = (np.sin((yy + np.sin(xx / 40) * 6) / 2.2) + 1) / 2
    tinta = (linhas > g * 1.1).astype(np.float32) * c.m
    papel = np.zeros_like(fr); papel[:] = (240, 215, 200)
    azul = np.array([170, 60, 30], np.float32)
    out = papel * (1 - tinta[..., None]) + azul * tinta[..., None]
    out = out.astype(np.uint8); cv2.rectangle(out, (20, 20), (w - 20, h - 20), (170, 60, 30), 4)
    L = camada(w, h); d = ImageDraw.Draw(L); v = c.a.texto or "219."
    for xy, a in [((40, 40), "la"), ((w - 40, 40), "ra"), ((40, h - 40), "ld"), ((w - 40, h - 40), "rd")]:
        d.text(xy, v, font=fonte(int(w * .08), "serif"), fill=(30, 60, 170), anchor=a)
    return cv2.addWeighted(fr, 1 - ease_io(c.p * 3), sobrepor(out, L), ease_io(c.p * 3), 0)

@efeito("mensagem-voz", False, "Bolha de mensagem de voz com onda tocando")
def fx_voz(fr, c):
    w, h = c.w, c.h; L = camada(w, h); d = ImageDraw.Draw(L); s = pop(c.p * 5)
    x0, y0 = int(w * .08), int(h * .12); bw, bh = int(w * .62 * s), int(h * .06)
    cartao(d, (x0, y0, x0 + bw, y0 + bh), bh // 2, (255, 255, 255, 245))
    d.ellipse((x0 + 12, y0 + 10, x0 + bh - 10, y0 + bh - 10), fill=(0, 122, 255))
    d.polygon([(x0 + bh * .42, y0 + bh * .32), (x0 + bh * .42, y0 + bh * .68), (x0 + bh * .68, y0 + bh * .5)], fill="white")
    rng = random.Random(5); n = 28
    for k in range(n):
        bx = x0 + bh + 8 + k * (bw - bh * 2) / n; a = rng.uniform(.2, 1) * bh * .35
        tocado = k / n < c.p; cor = (0, 122, 255) if tocado else (160, 160, 170)
        d.line((bx, y0 + bh / 2 - a, bx, y0 + bh / 2 + a), fill=cor, width=4)
    d.text((x0 + bw - 20, y0 + bh / 2), f"0:{int(c.t):02d}", font=fonte(int(w * .03), "sans"), fill=(80, 80, 80), anchor="rm")
    return sobrepor(fr, L)

@efeito("manga", True, "Quadro estilo mangá P&B com linhas de velocidade e palavra de impacto")
def fx_manga(fr, c):
    w, h = c.w, c.h; g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    ed = cv2.adaptiveThreshold(cv2.medianBlur(g, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 6)
    tons = np.where(g < 70, 0, 255).astype(np.uint8); pessoa = cv2.bitwise_and(ed, tons)
    fundo = np.full((h, w), 245, np.uint8); x, y, fw, fh = rosto(fr, c.m); cx, cy = x + fw // 2, y + fh // 2
    rng = random.Random(c.i // 2)
    for _ in range(90):
        a = rng.uniform(0, 2 * math.pi); r0 = rng.uniform(w * .45, w * .6)
        cv2.line(fundo, (int(cx + math.cos(a) * r0), int(cy + math.sin(a) * r0)), (int(cx + math.cos(a) * 2 * w), int(cy + math.sin(a) * 2 * w)), 0, rng.randint(1, 4))
    out = np.where(c.m > .5, pessoa, fundo); out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    L = camada(w, h); f = ajustar_fonte(c.a.texto or "IMPACTO", int(w * .9), int(w * .22), "cond")
    texto_c(ImageDraw.Draw(L), (w / 2, h * .7), c.a.texto or "IMPACTO", f, (255, 255, 255, 255), contorno=8)
    return sobrepor(out, L)

@efeito("dolly-zoom", True, "Vertigo: fundo dá zoom enquanto a pessoa fica parada")
def fx_dolly(fr, c):
    w, h = c.w, c.h; z = 1 + .5 * ease_io(c.p)
    M = cv2.getRotationMatrix2D((w / 2, h * .45), 0, z); fundo = cv2.warpAffine(fr, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    mm = c.m[..., None]; return (fr * mm + fundo * (1 - mm)).astype(np.uint8)

@efeito("jornal", False, "Capa de jornal com a pessoa em retícula (halftone)")
def fx_jornal(fr, c):
    w, h = c.w, c.h; L = Image.new("RGBA", (w, h), (238, 232, 218, 255)); d = ImageDraw.Draw(L)
    d.text((w / 2, h * .05), c.a.itens or "O Diário", font=fonte(int(w * .09), "serif"), fill=(20, 20, 20), anchor="mm")
    d.line((30, h * .09, w - 30, h * .09), fill=(20, 20, 20), width=3)
    tit = c.a.texto or "MANCHETE DO DIA"; f = ajustar_fonte(tit, w - 60, int(w * .12), "cond")
    d.text((w / 2, h * .15), tit, font=f, fill=(15, 15, 15), anchor="mm")
    px0, py0, pw, ph = int(w * .3), int(h * .22), int(w * .62), int(h * .38)
    foto = cv2.cvtColor(cv2.resize(fr, (pw, ph)), cv2.COLOR_BGR2GRAY); ht = Image.new("L", (pw, ph), 235); dh = ImageDraw.Draw(ht)
    for yy in range(0, ph, 6):
        for xx in range(0, pw, 6):
            r = (1 - foto[yy, xx] / 255) * 3.6
            if r > .3: dh.ellipse((xx - r, yy - r, xx + r, yy + r), fill=20)
    L.paste(ht.convert("RGBA"), (px0, py0))
    rng = random.Random(2)
    for col, (x0, x1) in enumerate([(30, px0 - 15), (30, w - 30)]):
        for k in range(30 if col == 0 else 18):
            yy = (h * .24 if col == 0 else h * .63) + k * 13
            d.line((x0, yy, x0 + (x1 - x0) * rng.uniform(.7, 1), yy), fill=(90, 90, 90), width=5)
    out = to_bgr(L); k = ease_io(c.p * 4)
    return cv2.addWeighted(fr, 1 - k, out, k, 0)

@efeito("papel-rasgado", False, "Papel rasga revelando outro quadro (--imagem) ")
def fx_rasgado(fr, c):
    w, h = c.w, c.h; outro = cv2.resize(cv2.imread(c.a.imagem), (w, h)) if c.a.imagem else np.full_like(fr, 240)
    k = ease_io(c.p); rng = np.random.default_rng(4); xs = np.linspace(0, w, 40)
    borda = h * .5 + np.cumsum(rng.normal(0, 8, 40)); abre = k * h * .6
    mask = np.zeros((h, w), np.uint8)
    top = np.int32(np.c_[np.r_[0, xs, w], np.r_[0, borda - abre, 0]])
    bot = np.int32(np.c_[np.r_[0, xs, w], np.r_[h, borda + abre, h]])
    cv2.fillPoly(mask, [top, bot], 255)
    out = np.where(mask[..., None] > 0, fr, outro)
    cv2.polylines(out, [np.int32(np.c_[xs, borda - abre]), np.int32(np.c_[xs, borda + abre])], False, (250, 250, 250), 6)
    return out

@efeito("desintegracao", True, "Pessoa se desfaz em partículas (estilo estalo)")
def fx_desint(fr, c):
    w, h = c.w, c.h; fundo = c.bg if c.bg is not None else cv2.GaussianBlur(fr, (61, 61), 0)
    out = fundo.copy(); cel = 4; k = ease_io(c.p)
    ys, xs = np.where(c.m[::cel, ::cel] > .5); ys *= cel; xs *= cel
    rng = np.random.default_rng(7); lim = rng.random(len(xs))
    ordem = (xs / w * .6 + lim * .4)
    vivo = ordem > k
    out_m = c.m.copy()
    for x, y, o, v in zip(xs, ys, ordem, vivo):
        if v: continue
        dt = (k - o) * 3; nx, ny = int(x + dt * 120 + math.sin(y) * 20), int(y - dt * 60)
        out_m[y:y + cel, x:x + cel] = 0
        if 0 <= nx < w - cel and 0 <= ny < h - cel and dt < 1:
            out[ny:ny + 2, nx:nx + 2] = fr[y, x]
    mm = out_m[..., None]; return (fr * mm + out * (1 - mm)).astype(np.uint8)

@efeito("cta-saiba-mais", False, "Tela final 'Toque em Saiba mais' com marca-texto e seta")
def fx_cta(fr, c):
    w, h = c.w, c.h; L = Image.new("RGBA", (w, h), (12, 12, 14, 255)); d = ImageDraw.Draw(L)
    d.text((w / 2, h * .38), c.a.itens or "✺ Sua Marca", font=fonte(int(w * .045), "bold"), fill=(255, 255, 255), anchor="mm")
    d.text((w / 2, h * .46), "Toque em", font=fonte(int(w * .1), "bold"), fill=(255, 255, 255), anchor="mm")
    txt = c.a.texto or "Saiba mais"; f = fonte(int(w * .1), "bold"); bw = f.getbbox(txt)[2]; k = ease_out(c.p * 3)
    d.rectangle(((w - bw) / 2 - 18, h * .5, (w - bw) / 2 - 18 + (bw + 36) * k, h * .58), fill=(245, 200, 50))
    d.text((w / 2, h * .54), txt, font=f, fill=(0, 0, 0), anchor="mm")
    if c.p > .3:
        yb = h * .64 + math.sin(c.t * 8) * 12
        d.line((w / 2, yb, w / 2, yb + h * .08), fill=(245, 200, 50), width=12)
        d.polygon([(w / 2 - 35, yb + h * .07), (w / 2 + 35, yb + h * .07), (w / 2, yb + h * .11)], fill=(245, 200, 50))
    return to_bgr(L)

@efeito("pb-circulo", True, "Preto e branco com círculo de luz atrás + texto serifado calmo")
def fx_pb(fr, c):
    w, h = c.w, c.h; g = cv2.cvtColor(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    x, y, fw, fh = rosto(fr, c.m); bg = np.full_like(fr, 225); R = int(w * .45 * ease_out(c.p * 3))
    cv2.circle(bg, (x + fw // 2, y + fh // 2), R, (250, 250, 250), -1, cv2.LINE_AA)
    mm = c.m[..., None]; out = (g * mm + bg * (1 - mm)).astype(np.uint8)
    if c.a.texto:
        L = camada(w, h); linhas = c.a.texto.split("|")
        for k, ln in enumerate(linhas):
            texto_c(ImageDraw.Draw(L), (w / 2, h * .8 + k * w * .07), ln, fonte(int(w * .055), "serif_it"), (255, 255, 255, int(255 * clamp(c.p * 3 - k * .3))))
        out = sobrepor(out, L)
    return out

@efeito("rastreamento-facial", True, "HUD de rastreamento facial com malha de pontos e cantos")
def fx_rastreio(fr, c):
    w, h = c.w, c.h; x, y, fw, fh = rosto(fr, c.m); out = (fr * .85).astype(np.uint8)
    L = camada(w, h); d = ImageDraw.Draw(L); rng = random.Random(9)
    vis = clamp(c.p * 1.5)
    for _ in range(120):
        px, py = x + rng.uniform(.1, .9) * fw, y + rng.uniform(.05, 1.05) * fh
        if (py - y) / fh < vis * 1.1: d.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(255, 255, 255, 220))
    sy = y + fh * 1.1 * vis; d.line((x, sy, x + fw, sy), fill=(80, 220, 255, 200), width=2)
    m = 30
    for (ax, ay, sx, sy2) in [(x - m, y - m, 1, 1), (x + fw + m, y - m, -1, 1), (x - m, y + fh + m, 1, -1), (x + fw + m, y + fh + m, -1, -1)]:
        d.line((ax, ay, ax + sx * 40, ay), fill="white", width=3); d.line((ax, ay, ax, ay + sy2 * 40), fill="white", width=3)
    fm = fonte(int(w * .03), "mono")
    d.text((x - m, y - m - 50), "RASTREAMENTO FACIAL", font=fm, fill=(255, 255, 255))
    d.text((x - m, y - m - 25), f"▸ VARRENDO {int(vis*100)}%", font=fm, fill=(255, 255, 255))
    return sobrepor(out, L)

@efeito("titulo-estilo", True, "Tipografia editorial laranja (bold + script) atrás da pessoa")
def fx_titulo(fr, c):
    w, h = c.w, c.h; partes = (c.a.texto or "O ESTILO|das|PALAVRAS").split("|"); cor = hex2rgb(c.a.cor or "#f39a1e")
    L = camada(w, h); d = ImageDraw.Draw(L)
    for k, p in enumerate(partes):
        q = ease_out(c.p * 4 - k * .4); n = int(len(p) * q)
        tipo = "serif_it" if k % 2 else "cond"; f = ajustar_fonte(p, int(w * .85), int(w * (.17 if k % 2 else .14)), tipo)
        texto_c(d, (w / 2, h * (.55 + k * .08)), p[:n], f, cor + (255,), contorno=0)
    return compor_atras(fr, L, c.m) if c.a.itens == "atras" else sobrepor(fr, L)

@efeito("recorte-colagem", False, "Palavra em letras recortadas de revista (ransom note)")
def fx_colagem(fr, c):
    w, h = c.w, c.h; txt = c.a.texto or "COMPLETAMENTE"; L = camada(w, h); rng = random.Random(11)
    n = int(len(txt) * clamp(c.p * 2)); tam = int(w * .9 / max(len(txt), 1) * 1.2); x = (w - tam * .85 * len(txt)) / 2
    pal = [((250, 220, 60), (0, 0, 0)), ((20, 20, 20), (255, 255, 255)), ((230, 50, 50), (255, 255, 255)), ((255, 255, 255), (0, 0, 0)), ((60, 120, 230), (255, 255, 0))]
    for k, ch in enumerate(txt[:n]):
        bgc, fgc = rng.choice(pal); tipo = rng.choice(["bold", "serif", "cond", "mono"])
        e = Image.new("RGBA", (tam, int(tam * 1.2)), bgc + (255,)); ImageDraw.Draw(e).text((tam / 2, tam * .6), ch, font=fonte(int(tam * .8), tipo), fill=fgc, anchor="mm")
        e = e.rotate(rng.uniform(-12, 12), expand=True, resample=Image.BICUBIC)
        L.alpha_composite(e, (int(x + k * tam * .85), int(h * .6 + rng.uniform(-10, 10))))
    return sobrepor(fr, L)

@efeito("faixa-diagonal", True, "Faixa colorida diagonal com texto atrás da pessoa")
def fx_faixa(fr, c):
    w, h = c.w, c.h; cor = hex2rgb(c.a.cor or "#c8102e"); k = ease_out(c.p * 3)
    L = camada(w, h); faixa = Image.new("RGBA", (int(w * 2), int(w * .55)), cor + (255,))
    f = ajustar_fonte(c.a.texto or "ALGO MAIS ESPORTIVO", int(w * 1.3), int(w * .13), "cond")
    ImageDraw.Draw(faixa).text((faixa.width / 2, faixa.height / 2), c.a.texto or "ALGO MAIS ESPORTIVO", font=f, fill="white", anchor="mm")
    faixa = faixa.rotate(62, expand=True, resample=Image.BICUBIC)
    L.alpha_composite(faixa, (int(w / 2 - faixa.width / 2 + (1 - k) * w), int(h / 2 - faixa.height / 2)))
    bg = np.full_like(fr, 238); mm = c.m[..., None]; base = (fr * mm + bg * (1 - mm)).astype(np.uint8)
    return compor_atras(base, L, c.m)

@efeito("pixel-revelacao", True, "Quadro pixelado que vai ganhando definição (linha do tempo)")
def fx_pixel(fr, c):
    w, h = c.w, c.h; cel = max(1, int(40 * (1 - ease_io(c.p))) + 1)
    sm = cv2.resize(fr, (max(1, w // cel), max(1, h // cel)), interpolation=cv2.INTER_AREA)
    return cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST)

# ---------------------------------------------------------------- pipeline
class Ctx: pass

def processar(nome, entrada, saida, a):
    fn, precisa, _ = EFEITOS[nome]
    cap = cv2.VideoCapture(entrada); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(3)), int(cap.get(4)); total = int(cap.get(7))
    ini = int(a.inicio * fps); fim = min(total, int(a.fim * fps)) if a.fim else total
    tmp = tempfile.mktemp(suffix=".mp4")
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    hist_f, hist_m = [], []; i = 0; bg = None
    while True:
        ok, fr = cap.read()
        if not ok: break
        if ini <= i < fim:
            c = Ctx(); c.w, c.h, c.a, c.i = w, h, a, i - ini
            c.t = (i - ini) / fps; c.d = (fim - ini) / fps; c.p = c.t / max(c.d, 1e-6)
            c.m = mascara(fr) if precisa else None
            if precisa and bg is None:
                bg = cv2.inpaint(fr, (c.m > .3).astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA) if nome == "desintegracao" else None
            c.bg = bg
            hist_f.append(fr); hist_m.append(c.m); hist_f, hist_m = hist_f[-40:], hist_m[-40:]
            c.hist = lambda n: (hist_f[-n], hist_m[-n]) if len(hist_f) >= n else (None, None)
            fr = fn(fr, c)
        vw.write(fr); i += 1
        if i % 30 == 0: print(f"\r{nome}: {i}/{total}", end="", file=sys.stderr)
    vw.release(); print(file=sys.stderr)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-i", entrada, "-map", "0:v", "-map", "1:a?",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", saida], check=True)
    os.remove(tmp)

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "listar":
        for k, (_, m, d) in EFEITOS.items(): print(f"{k:22s} {'[recorte] ' if m else ''}{d}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("efeito", choices=list(EFEITOS)); ap.add_argument("entrada"); ap.add_argument("saida")
    ap.add_argument("--texto"); ap.add_argument("--itens"); ap.add_argument("--cor"); ap.add_argument("--imagem")
    ap.add_argument("--ativo", type=int); ap.add_argument("--inicio", type=float, default=0); ap.add_argument("--fim", type=float, default=0)
    a = ap.parse_args(); processar(a.efeito, a.entrada, a.saida, a)

if __name__ == "__main__":
    main()
