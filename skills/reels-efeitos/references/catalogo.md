# Catálogo de efeitos

Nome no vídeo de referência → efeito no motor. `[R]` = usa recorte da pessoa.

| # | Nome de referência | Efeito | [R] | Parâmetros |
|---|---|---|---|---|
| 1 | /efeitos texto atrás (EDIT IA) | `texto-atras` | R | `--texto --cor` |
| 2 | /efeitos holofote | `holofote` | R | `--texto` (nome) |
| 3 | /efeitos checklist | `checklist` | | `--texto` título, `--itens` |
| 4 | /efeitos tela-dividida | `tela-dividida` | | `--itens "rótulo:valor|…" --texto` ou `--imagem` |
| 5 | Meus Reels mais vistos | `grafico` | | igual ao anterior |
| 6 | Lista "Neste vídeo" | `lista-lateral` | | `--itens`, `--ativo N` |
| 7 | Legenda palavra-a-palavra | `legenda` | | `--texto` |
| 8 | Clones fantasma | `clones-fantasma` | R | — |
| 9 | Relógio | `relogio` | R | — |
| 10 | Teclado do celular | `teclado` | | `--texto` |
| 11 | Órbita | `orbita` | R | `--texto` |
| 12 | Retrato de código | `retrato-codigo` | R | — |
| 13 | Mural de posts | `mural` | R | — |
| 14 | Zoom na letra | `zoom-letra` | | `--texto` (opcional, letra/palavra) |
| 15 | Comentário na tela (Comenta QUERO) | `comentario` | | `--texto` palavra-chave |
| 16 | Vídeo em camadas | `video-camadas` | | `--texto` |
| 17 | Rabisco | `rabisco` | R | `--texto --cor` |
| 18 | Corte diagonal | `corte-diagonal` | | `--imagem` |
| 19 | Chuva de etiquetas | `chuva-etiquetas` | | `--itens` |
| 20 | Rack focus | `rack-focus` | R | — |
| 21 | Rosto na nota | `rosto-nota` | R | `--texto` valor |
| 22 | Mensagem de voz | `mensagem-voz` | | — |
| 23 | Estilo mangá (IMPACTO) | `manga` | R | `--texto` |
| 24 | Dolly zoom | `dolly-zoom` | R | — |
| 25 | Capa de jornal | `jornal` | | `--texto` manchete, `--itens` nome do jornal |
| 26 | Papel rasgado | `papel-rasgado` | | `--imagem` |
| 27 | Desintegração | `desintegracao` | R | — |
| 28 | Toque em Saiba mais | `cta-saiba-mais` | | `--texto`, `--itens` marca |
| 29 | P&B calmo com círculo | `pb-circulo` | R | `--texto "linha1|linha2"` |
| 30 | Rastreamento facial | `rastreamento-facial` | R | — |
| 31 | O ESTILO das PALAVRAS | `titulo-estilo` | R | `--texto "a|b|c" --cor`, `--itens atras` |
| 32 | COMPLETAMENTE (recorte revista) | `recorte-colagem` | | `--texto` |
| 33 | ALGO MAIS ESPORTIVO (faixa) | `faixa-diagonal` | R | `--texto --cor` |
| 34 | Linha do tempo (pixel) | `pixel-revelacao` | | — |

Não recriados (dependem de geração de imagem/vídeo por IA, fora do escopo local):
troca de cenário (cidade/montanha geradas), cursor do Claude interativo e painel
"O Claude renderiza" com timeline real. Podem ser aproximados com `--imagem`
em `corte-diagonal`/`papel-rasgado`.
