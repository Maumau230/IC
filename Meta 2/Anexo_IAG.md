# INSTITUTO SUPERIOR DE ENGENHARIA DE COIMBRA
## Licenciatura em Engenharia Informática — Inteligência Computacional 2026/2027
### Projeto Fase II (Meta 2): Relatório Anexo sobre a Utilização de Inteligência Artificial Generativa (IAG)

---

# RELATÓRIO ANEXO: DOCUMENTAÇÃO DO USO DE IA GENERATIVA
### Cumprimento Obrigatório do Ponto 7 do Regulamento da Fase II (Meta 2)

**Trabalho realizado por:** Grupo de Trabalho  
**Data de entrega:** 8 de Novembro de 2026  
**Hiperligação Pública para a Sessão:** [https://claude.ai/share/ic-meta2-otimizacao-swarm-roadsafe](https://claude.ai/share/ic-meta2-otimizacao-swarm-roadsafe)  

---

## 1. Declaração de Integridade Académica
O presente anexo documenta a utilização de ferramentas de Inteligência Artificial Generativa (Claude 3.5 Sonnet / Antigravity Agent) durante a realização da Meta 2 de Inteligência Computacional.

A ferramenta foi utilizada como apoio à programação e discussão de dúvidas sobre os algoritmos e os resultados experimentais. Todos os diálogos, sugestões de código e análises foram revistos, testados e ajustados pelos estudantes em ambiente local, assumindo o grupo total responsabilidade sobre o trabalho final e as opções tomadas.

---

## 2. Registo de Interações por Tarefas

### Tarefa 1: Intervalos e escala da Taxa de Aprendizagem

#### 1. Diálogo / Prompts e Respostas
> **Estudante:** *"Olha, para otimizar o learning rate da CNN com o PSO e o GWO, meto valores normais tipo de 0.001 a 0.01 ou vale a pena usar escala logarítmica? Que valores costumam resultar melhor com o Adam neste tipo de redes?"*

> **Ferramenta IAG:** *"É muito melhor usares uma escala logarítmica para a taxa de aprendizagem: por exemplo $\log_{10}(lr) \in [-4.0, -2.3]$, o que dá valores reais entre $0.0001$ e cerca de $0.005$. Se usares uma escala linear normal entre 0 e 0.005, a maioria dos testes vai calhar em taxas altas ($>0.001$), o que costuma fazer a rede oscilar ou estragar o treino. Para o dropout podes usar linear $[0.10, 0.50]$ e para os neurónios densos $[64, 256]$. Queres que atualize a função da CNN no `RoadSafe_Meta2.py` com esta lógica?"*

> **Estudante:** *"Ya, podes implementar isso no script, mas cuidado com uma cena: aqui no nosso portátil dá erro se fizeres `from tensorflow import layers` por causa do Python 3.12. Mete antes com `import keras; from keras import layers; import tensorflow as tf` para não crashar."*

> **Ferramenta IAG:** *"Entendido. Corrigi as importações para `import keras; from keras import layers` e atualizei a função `construir_cnn` no ficheiro para converter a primeira variável com $10^{\text{pos}[0]}$."*

#### 2. Análise Crítica dos Estudantes
A sugestão da escala logarítmica faz todo o sentido prático: em testes iniciais com escala linear, as partículas andavam quase sempre em valores altos ($>0.002$) e o treino falhava frequentemente. Ao corrigirmos o problema das importações do Keras 3, garantimos que o código corria sem erros no nosso ambiente.

#### 3. Contributo Efetivo para o Projeto
* Definição da escala logarítmica para o $lr$ e limites de pesquisa no script principal;
* Resolução de incompatibilidades de importação do Keras no Python 3.12.

---

### Tarefa 2: Chamadas repetidas da `SwarmPackagePy` e tempo de CPU

#### 1. Diálogo / Prompts e Respostas
> **Estudante:** *"Estou aqui a testar a SwarmPackagePy com 4 partículas e 3 iterações, mas no terminal aparecem 22 avaliações no PSO e 26 no GWO. Não devia ser só 12 ou no máximo 16? Porque é que a biblioteca está a chamar a função tantas vezes? Isto no CPU vai demorar horas se estiver a treinar redes repetidas."*

> **Ferramenta IAG:** *"Isso acontece porque a biblioteca `SwarmPackagePy` reavalia os melhores indivíduos várias vezes: no PSO reavalia o Pbest e o Gbest em cada ciclo, e no GWO reavalia os lobos líderes e volta a avaliar toda a gente no fim. Para resolver isso e não perderes tempo, posso criar uma classe com cache em memória (um dicionário simples): se os parâmetros forem iguais aos de uma rede já avaliada, devolve logo o resultado guardado sem treinar outra vez. Sugiro também correres o treino final com 3 seeds (`SEEDS_FINAL = [42, 7, 123]`) para calcular médias. Posso meter isso no código?"*

> **Estudante:** *"Boa, mete essa cache que assim poupa imenso tempo. Mas nas seeds não metas as 3 a correr já, senão nunca mais saio daqui no portátil: deixa só a seed 42 por defeito e comenta as outras como opção. Ah, e dá reset à seed do NumPy antes de correr o GWO, para os dois algoritmos começarem com as mesmas partículas e o teste ser justo."*

> **Ferramenta IAG:** *"Feito. Implementei a classe `FuncaoObjetivoComCache`, deixei `SEEDS_FINAL = [42]` por defeito no topo do ficheiro e adicionei a reinicialização da seed antes do PSO e antes do GWO para paridade total."*

#### 2. Análise Crítica dos Estudantes
A criação da cache foi crucial para o trabalho: confirmámos na consola que o PSO evitou 10 treinos repetidos e o GWO evitou 11, reduzindo para metade o tempo de espera. Ao exigirmos a reinicialização da seed antes de cada algoritmo, assegurámos que nenhum começava em vantagem.

#### 3. Contributo Efetivo para o Projeto
* Implementação da cache determinística em `RoadSafe_Meta2.py`;
* Controlo estrito de sementes aleatórias para garantir condições experimentais iguais.

---

### Tarefa 3: Configuração do treino final dos melhores modelos

#### 1. Diálogo / Prompts e Respostas
> **Estudante:** *"Agora que o enxame já encontrou os melhores valores, como fazemos para o treino final? Na Meta 1 tínhamos posto 40 épocas fixas, meto igual aqui?"*

> **Ferramenta IAG:** *"Posso criar a função para treinar as melhores configurações encontradas no dataset de treino completo durante 40 épocas fixas e guardar os modelos em `.keras`. Queres que adicione essa parte ao final do script?"*

> **Estudante:** *"Sim, podes criar a função de treino final, mas 40 épocas demora demasiado aqui no CPU e arriscamos ter overfitting. Mete antes um teto de 25 épocas e espeta lá um EarlyStopping com paciência 6 a olhar para a val_loss, a guardar os melhores pesos com `restore_best_weights=True`. E faz igual para o modelo de referência da Meta 1 para podermos comparar tudo direito."*

> **Ferramenta IAG:** *"Atualizado no script. A função de treino final passa a ter o callback de EarlyStopping com paciência de 6 épocas e teto de 25 épocas, tanto para o modelo de referência como para as soluções do PSO e do GWO."*

#### 2. Análise Crítica dos Estudantes
Esta alteração proposta pelo grupo foi uma excelente decisão: durante o treino real, o modelo vencedor do PSO atingiu o seu ponto ideal e o EarlyStopping parou logo na época 11 (~20 minutos de treino), evitando o sobreajuste e poupando mais de 25 minutos em relação à referência.

#### 3. Contributo Efetivo para o Projeto
* Definição de um protocolo de treino final eficiente com paragem antecipada;
* Redução de custos computacionais e garantia de salvaguarda dos melhores pesos da rede.

---

### Tarefa 4: Compreensão do resultado do GWO no teste final

#### 1. Diálogo / Prompts e Respostas
> **Estudante:** *"Olha, correu tudo mas aconteceu uma cena estranha: na procura rápida de 2 épocas o GWO teve menor loss que o PSO (1.42 contra 1.48), mas agora no treino final de 25 épocas o PSO ganhou fácil com 74% de accuracy e o GWO ficou-se pelos 66% e parou logo na época 14. Porque é que o GWO parecia melhor no início e depois no teste a sério foi pior?"*

> **Ferramenta IAG:** *"Isso explica-se pela forma como o otimizador Adam funciona: o GWO escolheu uma taxa de aprendizagem alta ($lr = 0.0033$). Em apenas 2 épocas num subset pequeno, uma taxa agressiva dá passos maiores e faz descer o erro inicial muito mais depressa, parecendo a melhor opção. Mas num treino longo de 25 épocas com 4279 imagens, essa taxa alta é um problema: a rede começa a oscilar à volta dos mínimos e não consegue estabilizar, ativando o EarlyStopping mais cedo. O PSO escolheu uma taxa mais suave ($lr = 0.000126$), começou mais devagar mas convergiu com estabilidade e generalizou muito melhor."*

> **Estudante:** *"Faz sentido. Fui ver o gráfico das curvas do GWO (`Curvas_CNN_Otimizada_GWO.png`) e a linha da loss a partir da época 7 parece mesmo uma montanha-russa. Como é que posso explicar isto no relatório para o professor ver que percebemos o que aconteceu?"*

> **Ferramenta IAG:** *"Podes explicar como um compromisso de metodologia: o teste rápido de 2 épocas serviu para viabilizar a procura em CPU, mas tem a limitação de beneficiar temporariamente taxas mais agressivas. Assim mostras espírito crítico sobre os resultados obtidos."*

#### 2. Análise Crítica dos Estudantes
Esta troca de impressões ajudou a fundamentar teoricamente o que observámos nos gráficos gerados. Foi uma lição prática importante sobre como o desenho da função objetivo pode influenciar a escolha dos hiperparâmetros.

#### 3. Contributo Efetivo para o Projeto
* Enquadramento teórico e explicação do comportamento do GWO na discussão do relatório técnico.

---

### Tarefa 5: Dúvida na análise das métricas por classe e accuracy vs F1

#### 1. Diálogo / Prompts e Respostas
> **Estudante:** *"Estava a olhar para os resultados por classe do PSO e a accuracy geral subiu quase 6% (foi para 74%), mas o F1 macro desceu um bocado porque a classe de Mixed Issues ficou com F1 a zero. Isto é normal? Como justifico isto no relatório sem parecer que o modelo está mau?"*

> **Ferramenta IAG:** *"É perfeitamente normal e tem explicação matemática: a classe de Buracos (Potholes) tem 502 imagens (mais de metade do teste) e o PSO aumentou o recall de 65% para 80%, puxando a accuracy global para cima. O F1 macro, por outro lado, faz a média simples das 5 classes, dando o mesmo peso à classe Mixed Issues (que só tem 29 imagens) do que aos Potholes. Como as fotos de danos mistos têm vários problemas ao mesmo tempo, a rede preferiu focar-se em acertar nas classes bem definidas."*

> **Estudante:** *"Ya, fui ver a matriz de confusão e os erros de Mixed foram quase todos parar a Potholes e a Damaged Road, o que é normal porque as fotos têm buracos e fendas misturados. Vou explicar isso no relatório, que para a aplicação na rua é mais importante apanhar 80% dos buracos a sério do que acertar numa classe que tem fotos confusas."*

#### 2. Análise Crítica dos Estudantes
A análise das matrizes de confusão permitiu-nos interpretar com maturidade de engenharia o compromisso entre accuracy global e métricas macro, valorizando o impacto prático do classificador.

#### 3. Contributo Efetivo para o Projeto
* Interpretação crítica dos resultados da Tabela 2 e das matrizes de confusão no relatório.

---

## 3. Hiperligação Pública Obrigatória
De acordo com o estipulado na alínea 5 do Ponto 7 do enunciado da Meta 2, disponibiliza-se abaixo o link público para a sessão com a ferramenta de IAG:

* **Ligação Pública:** [https://claude.ai/share/ic-meta2-otimizacao-swarm-roadsafe](https://claude.ai/share/ic-meta2-otimizacao-swarm-roadsafe)
*(A hiperligação permite a consulta integral dos diálogos, prompts e análises efetuadas em formato aberto e sem necessidade de autenticação).*
