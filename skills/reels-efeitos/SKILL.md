---
name: reels-efeitos
description: Aplicar efeitos de edição de Reels/Stories 9:16 (texto atrás da pessoa, holofote, checklist, clones, órbita, ASCII, mangá, jornal, nota, desintegração, CTA Saiba mais e outros 25) num vídeo do usuário via script Python/ffmpeg.
---

# Reels Efeitos

Motor local que recria 35 efeitos de edição vistos em Reels de "edição com IA".
Tudo roda em `scripts/efeitos.py` (OpenCV + Pillow + ffmpeg). Efeitos marcados
`[recorte]` separam a pessoa do fundo com o modelo `u2net_human_seg` (ONNX,
baixado do GitHub na 1ª execução para `~/.cache/reels-efeitos/`).

## Quando usar
O usuário manda um vídeo (de preferência vertical, uma pessoa falando) e pede
um efeito: "texto atrás de mim", "efeito holofote", "checklist", "estilo mangá",
"vira nota de dinheiro", "tela final Saiba mais" etc. Também para montar um
Reel com vários efeitos em sequência.

## Preparação (uma vez por sessão)
```bash
pip install --break-system-packages opencv-python-headless pillow numpy onnxruntime
which ffmpeg
python3 scripts/efeitos.py listar
```

## Uso
```bash
python3 scripts/efeitos.py <efeito> entrada.mp4 saida.mp4 \
  [--texto "..."] [--itens "a|b|c"] [--cor "#ff4d4d"] [--imagem outra.png] \
  [--ativo 3] [--inicio 2.0] [--fim 5.5]
```
- `--inicio/--fim` (segundos) limitam o efeito a um trecho; o resto passa intacto. A animação usa o progresso 0→1 dentro do trecho.
- O áudio original é preservado.
- Para sequências: rode um efeito por trecho encadeando saídas (saída de um vira entrada do próximo), cada um com seu `--inicio/--fim`.

## Catálogo (nome → o que faz → parâmetros úteis)
Ver `references/catalogo.md` para a lista completa com o nome do efeito no vídeo de referência.

Atalhos mais usados:
| Pedido | Efeito | Exemplo |
|---|---|---|
| Texto gigante atrás da pessoa | `texto-atras` | `--texto "EDIT IA" --cor "#ff3b3b"` |
| Holofote com nome atrás da cabeça | `holofote` | `--texto "JONATHAN"` |
| Painel de tarefas marcando sozinho | `checklist` | `--itens "Achou o rosto|Recortou|..."` |
| Gráfico em cima, vídeo embaixo | `tela-dividida` | `--itens "A:120|B:80" --texto "Título"` |
| Legenda palavra a palavra | `legenda` | `--texto "frase falada"` |
| CTA final | `cta-saiba-mais` | `--itens "✺ Marca"` |

## Regras de qualidade
1. Gere sempre uma prévia curta antes do vídeo todo: `--inicio X --fim X+2` e extraia um quadro com `ffmpeg -ss … -frames:v 1` para olhar.
2. Efeitos `[recorte]` levam ~0,3 s/quadro em CPU. Para vídeos longos, aplique só no trecho.
3. Fundo poluído ou mais de uma pessoa piora o recorte; avise o usuário.
4. Não use logos, personagens ou marcas de terceiros nos textos; use o nome/marca do próprio usuário.
5. Entregue o .mp4 final ao usuário e diga qual efeito/trecho foi aplicado.

## Limitações conhecidas
- Rosto é estimado pelo topo da silhueta (não há detector facial); com pessoa de costas ou cortada, o posicionamento de `holofote`, `orbita`, `relogio`, `pb-circulo`, `rastreamento-facial` pode errar.
- `legenda` distribui as palavras igualmente no tempo; para sincronia real, quebre em trechos com `--inicio/--fim` ou transcreva antes (ex.: Whisper) e rode por frase.
- Fontes: DejaVu (Linux). No Mac/Windows cai para Helvetica/Arial/Impact.
