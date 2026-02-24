#!/usr/bin/env python3
import argparse, os, re, sys, json, random, uuid, hashlib
from datetime import datetime
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import igraph as ig
import leidenalg
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)

# Optional: spaCy for noun phrase extraction
try:
    import spacy
    NLP = spacy.load('en_core_web_sm')
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def is_low_info(text):
    if 'asset_pointer' in text or 'sediment://' in text:
        return True
    if re.match(r'\[None\]\s+system:', text):
        return True
    if '{' in text and '"content_type"' in text and ('size_bytes' in text or 'asset_pointer' in text):
        return True
    # Strip ChatGPT/system scaffolding patterns
    if re.search(r'model set context updated', text, re.IGNORECASE):
        return True
    if re.search(r'filecite', text, re.IGNORECASE):
        return True
    if re.search(r'include.*filecite', text, re.IGNORECASE):
        return True
    if re.search(r'make sure to include', text, re.IGNORECASE):
        return True
    if re.search(r'fileciteturn\d+file\d+', text):
        return True
    return False

def sample_conversations(corpus_dir, max_docs=5000, max_windows_per_doc=50, total_cap=150000, seed=42):
    print(f"[DEBUG] sample_conversations called with: max_docs={max_docs}, max_windows_per_doc={max_windows_per_doc}, total_cap={total_cap}")
    random.seed(seed)
    np.random.seed(seed)
    files = sorted([f for f in os.listdir(corpus_dir) if f.endswith('.txt')])
    random.shuffle(files)
    selected_files = files[:max_docs]
    windows = []
    for filename in selected_files:
        if len(windows) >= total_cap:
            break
        filepath = os.path.join(corpus_dir, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        if len(lines) < 3:
            continue
        conv_id_match = re.search(r'ID:\s*(.+)', lines[1])
        conv_id = conv_id_match.group(1).strip() if conv_id_match else filename
        created_match = re.search(r'Created:\s*(.+)', lines[2])
        create_ts = float(created_match.group(1).strip()) if created_match else None
        msgs = []
        for line in lines[3:]:
            line = line.rstrip('\n')
            m = re.match(r'\[(.*?)\]\s+(\w+):\s*(.*)', line)
            if not m:
                continue
            ts_str, role, text = m.groups()
            if is_low_info(text):
                continue
            timestamp = None
            if ts_str and ts_str != 'None':
                try:
                    timestamp = float(ts_str)
                except ValueError:
                    timestamp = create_ts
            else:
                timestamp = create_ts
            msgs.append({
                'role': role,
                'text': text,
                'timestamp': timestamp
            })
        window_size = random.choice([8, 12, 16, 20])
        stride = max(4, window_size // 2)
        for i in range(0, len(msgs) - window_size + 1, stride):
            if len(windows) >= total_cap:
                break
            win_msgs = msgs[i:i+window_size]
            combined_text = "\n".join(m['text'] for m in win_msgs)
            timestamps = [m['timestamp'] for m in win_msgs if m['timestamp']]
            avg_ts = np.mean(timestamps) if timestamps else create_ts
            windows.append({
                'chunk_id': f"{filename}:w{len(windows)}",
                'conv_id': conv_id,
                'timestamp': avg_ts,
                'text': combined_text
            })
            if len(windows) >= total_cap:
                break
    print(f"[DEBUG] Total windows generated: {len(windows)}")
    return windows

def compute_embeddings(texts, model_name='all-MiniLM-L6-v2'):
    model = SentenceTransformer(model_name, device='cuda')
    embs = model.encode(texts, batch_size=32, convert_to_numpy=True, show_progress_bar=True)
    return embs

STOPWORDS = set([
    'the','and','for','with','how','what','why','when','from','about','that','this','you','your','can','are','is','was','were','be','have','has','had','do','does','did','will','would','could','should','may','might','must','i','we','they','he','she','it','them','him','her','his','its','our','their','my','mine','yours','ours','theirs','not','no','yes','but','or','if','then','else','so','just','also','very','just','really','more','most','some','any','all','many','much','such','only','own','same','other','into','out','up','down','over','under','again','further','however','therefore','thus','hence','because','since','although','though','while','where','when','whether','either','neither','both','each','few','more','least','best','worst','better','worse','well','good','bad','high','low','big','small','long','short','new','old','young','early','late','first','last','next','previous','one','two','three','four','five','six','seven','eight','nine','ten','hundred','thousand','million','billion',
    'le','la','les','de','du','des','un','une','et','en','dans','pour','par','au','aux','avec','sur','est','être','cest','ça','oui','non','mais','ou','si','comme','ça','là','alors','donc','bref','genre','ouais','ben','tsé','mdr',
    'like','yeah','lol','mean','okay','ok','bro','xd','lmao','kinda','gonna','wanna','idk','imo','tbh','sure','right','actually','basically','really','dude','guys','stuff','thing','whatever','lmao','lmfao','rofl','smh','tbh','fr','cuz','coz','cause','cuz','coz',
    'get','got','getting','getting','gets','getting','gotten','getting','getting','getting','get','getting','getting','getting','get','gets','getting','getting','getting'
])

# Additional quality filters for titles
VERB_BLACKLIST = {
    'make', 'makes', 'made', 'making',
    'get', 'gets', 'got', 'getting',
    'take', 'takes', 'took', 'taking',
    'go', 'goes', 'went', 'going',
    'come', 'comes', 'came', 'coming',
    'know', 'knows', 'knew', 'knowing',
    'think', 'thinks', 'thought', 'thinking',
    'say', 'says', 'said', 'saying',
    'see', 'sees', 'saw', 'seeing',
    'look', 'looks', 'looked', 'looking',
    'feel', 'feels', 'felt', 'feeling',
    'want', 'wants', 'wanted', 'wanting',
    'need', 'needs', 'needed', 'needing',
    'like', 'likes', 'liked', 'liking',
    'love', 'loves', 'loved', 'loving',
    'hate', 'hates', 'hated', 'hating',
    'do', 'does', 'did', 'doing',
    'have', 'has', 'had', 'having',
    'be', 'am', 'is', 'are', 'was', 'were', 'being'
}

FILLER_BLACKLIST = {
    'sense', 'lot', 'rather', 'than', 'alright', 'okay', 'ok', 'yeah', 'yes', 'no', 'maybe',
    'guess', 'probably', 'definitely', 'sure', 'certainly', 'just', 'really', 'very', 'more',
    'most', 'some', 'any', 'all', 'many', 'much', 'such', 'only', 'own', 'same', 'other',
    'into', 'out', 'up', 'down', 'over', 'under', 'again', 'further', 'however', 'therefore',
    'thus', 'hence', 'because', 'since', 'although', 'though', 'while', 'where', 'when',
    'whether', 'either', 'neither', 'both', 'each', 'few', 'least', 'best', 'worst', 'better',
    'worse', 'well', 'good', 'bad', 'high', 'low', 'big', 'small', 'long', 'short', 'new',
    'old', 'young', 'early', 'late', 'first', 'last', 'next', 'previous', 'one', 'two', 'three',
    'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'hundred', 'thousand', 'million',
    'billion', 'thing', 'stuff', 'something', 'nothing', 'everything', 'anything', 'someone',
    'anyone', 'everyone', 'somebody', 'anybody', 'everybody', 'dont', 'don', 'know', 'im',
    'youre', 'hes', 'shes', 'its', 'were', 'was', 'weve', 'theyve', 'ive', 'youve', 'itve',
    'let', 'lets', 'let\'s', 'gonna', 'wanna', 'gotta', 'kinda', 'sorta', 'lol', 'lmao',
    'rofl', 'smh', 'tbh', 'fr', 'cuz', 'coz', 'cause', 'cause', 'cause'
}

CODE_BLACKLIST = {
    'usr', 'bin', 'env', '#!/', 'import', 'def', 'class', 'return', 'function', 'var', 'let',
    'const', 'if', 'else', 'for', 'while', 'switch', 'case', 'break', 'continue', 'try',
    'except', 'catch', 'finally', 'with', 'as', 'from', 'pass', 'yield', 'raise', 'assert',
    'lambda', 'global', 'nonlocal', 'del', 'print', 'exec', 'eval', 'open', 'file', 'write',
    'read', 'close', 'seek', 'tell', 'flush', 'format', 'join', 'split', 'replace', 'strip',
    'lstrip', 'rstrip', 'append', 'extend', 'insert', 'pop', 'remove', 'clear', 'sort',
    'reverse', 'copy', 'deepcopy', 'get', 'set', 'keys', 'values', 'items', 'update', 'dict',
    'list', 'tuple', 'set', 'frozenset', 'len', 'sum', 'max', 'min', 'sorted', 'enumerate',
    'zip', 'map', 'filter', 'reduce', 'any', 'all', 'isinstance', 'issubclass', 'type',
    'object', 'str', 'int', 'float', 'bool', 'bytes', 'bytearray', 'memoryview', 'range',
    'slice', 'property', 'staticmethod', 'classmethod', 'super', 'self', 'cls', 'this',
    'that', 'these', 'those', 'here', 'there', 'where', 'when', 'why', 'how', 'what', 'which',
    'who', 'whom', 'whose'
}

# Tiered token/phrase blacklists for entity filtering
TIER_A_TOKENS = {
    'http','https','www','com','png','jpg','pdf','sql','py','json','md',
    'click','button','field','input','link','image','server','row','column','grid','step'
}
TIER_B_PHRASES = {
    'link below','input field','image clickable','step according','server https','grid row','row column'
}
# Load entity blacklist overrides from workspace (expanded manually detected generic phrases)
_blacklist_override_path = '/home/crepe10o/.openclaw/workspace/entity_blacklist_overrides.txt'
if os.path.exists(_blacklist_override_path):
    with open(_blacklist_override_path, 'r') as bf:
        for line in bf:
            phrase = line.strip()
            if phrase:
                TIER_B_PHRASES.add(phrase)

# Common English nouns (concrete, domain-spanning)
NOUNS = {
    'pain','body','health','brain','mind','memory','learning','system','code','data','model','network','server','client','api','database','query','table','row','column','index','algorithm','function','class','method','variable','type','object','interface','protocol','server','client','request','response','error','log','file','folder','path','directory','project','repo','branch','commit','merge','push','pull','deploy','build','test','debug','performance','metric','latency','throughput','capacity','storage','disk','memory','cpu','gpu','cache','queue','topic','cluster','category','tag','label','note','document','page','link','graph','node','edge','vertex','weight','distance','similarity','cosine','embedding','vector','dimension','feature','label','target','train','fit','predict','inference','training','validation','test','accuracy','precision','recall','f1','loss','gradient','descent','optimizer','learning_rate','epoch','batch','dataset','dataloader','augmentation','preprocessing','normalization','standardization','scaling','encoding','decoding','encryption','decryption','key','value','pair','map','reduce','filter','sort','search','query','index','lookup','cache','hit','miss','eviction','ttl','timeout','retry','backoff','circuit','breaker','rate_limit','quota','throttle','priority','queue','scheduler','worker','thread','process','async','await','promise','future','callback','event','listener','handler','middleware','pipeline','stage','step','phase','task','job','workflow','orchestration','deployment','release','version','rollback','rollout','monitor','alert','dashboard','report','log','trace','span','metric','counter','gauge','histogram','summary','tag','dimension','label','annotation','comment','review','approval','reject','merge','conflict','resolution','diff','patch','commit','push','pull','fetch','clone','fork','branch','tag','release','changelog','documentation','readme','license','terms','policy','privacy','security','auth','login','logout','register','profile','settings','preferences','theme','dark','light','font','color','size','layout','grid','list','table','card','modal','dropdown','menu','button','input','field','form','submit','reset','validate','sanitize','escape','encrypt','decrypt','hash','salt','pepper','token','cookie','session','cache','localstorage','sessionstorage','indexeddb','sqlite','postgres','mysql','mongodb','redis','elastic','kafka','rabbitmq','sqs','sns','cloud','aws','azure','gcp','docker','kubernetes','helm','terraform','ansible','puppet','chef','jenkins','gitlab','github','bitbucket','s3','ec2','lambda','fargate','eks','gke','aks','vpc','subnet','gateway','firewall','acl','role','permission','policy','bucket','object','blob','file','directory','path','url','uri','endpoint','port','socket','tcp','udp','http','https','ssh','ssl','tls','certificate','key','pem','der','p12','jwt','oidc','saml','ldap','oauth','openid','connect','authorize','authenticate','identity','user','admin','group','team','org','organization','account','billing','invoice','payment','subscription','plan','free','paid','enterprise','support','ticket','chat','email','sms','push','notification','badge','score','level','rank','achievement','quest','mission','goal','objective','task','item','inventory','shop','cart','checkout','order','product','category','collection','variant','sku','price','discount','coupon','tax','shipping','address','contact','phone','email','name','first','last','full','username','password','secret','api_key','access_token','refresh_token','client_id','client_secret','redirect_uri','scope','claim','resource','server','client','endpoint','method','get','post','put','patch','delete','head','options','trace','connect','status','code','ok','error','success','fail','pending','processing','completed','cancelled','refunded','partial','full','half','quarter','third','two','three','four','five','six','seven','eight','nine','ten','dozen','hundred','thousand','million','billion','trillion','percent','ratio','fraction','decimal','integer','float','double','string','char','text','binary','base64','hex','utf8','ascii','unicode','emoji','icon','image','video','audio','stream','buffer','chunk','packet','frame','tile','bit','byte','kilobyte','megabyte','gigabyte','terabyte','petabyte','exabyte','zettabyte','yottabyte','bandwidth','throughput','latency','jitter','packet_loss','retransmission','congestion','queue','buffer','overflow','underflow','deadlock','livelock','starvation','race','condition','mutex','lock','semaphore','barrier','atomic','transaction','commit','rollback','isolate','durable','consistent','available','partition','tolerant','cap','base','acid','eventual','strong','weak','read','write','lock','lease','token','bucket','leaky','token','counter','rate','limit','quota','throttle','backoff','exponential','jitter','retry','circuit','breaker','timeout','deadline','ttl','expire','evict','recache','invalidate','refresh','reload','reconnect','handshake','hello','goodbye','shutdown','startup','bootstrap','initialize','finalize','cleanup','dispose','destroy','create','read','update','delete','list','search','filter','sort','paginate','cursor','offset','limit','page','size','count','total','has_more','has_previous','next','prev','first','last','middle','center','align','justify','margin','padding','border','radius','shadow','opacity','transform','translate','rotate','scale','skew','matrix','perspective','origin','z_index','stack','layer','level','depth','front','back','top','bottom','left','right','up','down','in','out','enter','exit','hover','click','tap','press','drag','drop','swipe','scroll','zoom','pinch','rotate','tilt','shake','gesture','touch','mouse','keyboard','event','listener','handler','callback','promise','future','async','await','concurrent','parallel','sequential','sync','async','blocking','nonblocking','io','cpu','disk','network','latency','throughput','bandwidth','capacity','load','stress','test','benchmark','profile','trace','debug','log','error','warn','info','verbose','silly','fatal','panic','recover','exception','try','catch','finally','throw','raise','assert','assume','precondition','postcondition','invariant','contract','type','interface','class','struct','enum','union','tuple','list','array','vector','map','dict','set','hash','tree','graph','node','edge','vertex','parent','child','sibling','ancestor','descendant','root','leaf','branch','path','cycle','loop','recursion','iteration','while','for','do','repeat','until','if','else','elif','switch','case','default','break','continue','return','yield','goto','label','function','procedure','subroutine','method','coroutine','generator','closure','lambda',' curry','partial','memoize','cache','debounce','throttle','pipe','compose','map','reduce','filter','fold','scan','zip','unzip','flatten','flatmap','groupby','partition','split','join','concat','slice','splice','push','pop','shift','unshift','insert','remove','delete','clear','find','index','includes','contains','empty','null','undefined','none','nothing','nil','false','true','yes','no','maybe','some','all','any','every','none','count','length','size','width','height','depth','area','volume','perimeter','circumference','diameter','radius','angle','degree','radian','pi','euler','tau','infinity','nan','float','int','integer','real','complex','imaginary','rational','irrational','prime','odd','even','positive','negative','zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve','thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen','twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety','hundred','thousand','million','billion','trillion','quadrillion','quintillion','sextillion','septillion','octillion','nonillion','decillion','googol','googolplex','aleph','beth','gamma','delta','epsilon','zeta','eta','theta','iota','kappa','lambda','mu','nu','xi','omicron','pi','rho','sigma','tau','upsilon','phi','chi','psi','omega','alpha','beta','gamma','delta','epsilon','zeta','eta','theta','iota','kappa','lambda','mu','nu','xi','omicron','pi','rho','sigma','tau','upsilon','phi','chi','psi','omega'
}

def extract_ngrams(text, min_n=2, max_n=3):
    words = re.findall(r'\b\w[\w\-_]+\b', text.lower())
    ngrams = []
    for n in range(min_n, max_n+1):
        for i in range(len(words)-n+1):
            gram = words[i:i+n]
            if all(w not in STOPWORDS and len(w) > 2 for w in gram):
                ngrams.append(' '.join(gram))
    return ngrams

def score_ngrams(chunks, idxs):
    # Collect ngrams with metadata
    ngram_data = defaultdict(lambda: {'freq':0, 'convs':set(), 'months':set()})
    for i in idxs:
        c = chunks[i]
        txt = c['text']
        ngrams = extract_ngrams(txt)
        for ng in ngrams:
            ngram_data[ng]['freq'] += 1
            ngram_data[ng]['convs'].add(c['conv_id'])
            if c['timestamp']:
                ngram_data[ng]['months'].add(datetime.fromtimestamp(c['timestamp']).strftime('%Y-%m'))
    # Score
    scored = []
    for ng, data in ngram_data.items():
        if len(ng) < 5:
            continue
        f = data['freq']
        convs = len(data['convs'])
        months = len(data['months'])
        score = f * np.log1p(convs) * np.log1p(months)
        scored.append((ng, score, convs, months))
    scored.sort(key=lambda x: -x[1])
    return scored

def choose_title_phrases(scored_ngrams, old_title_phrase1=None, old_score=None, rename_threshold=1.15):
    if not scored_ngrams:
        return None, None
    # Pick top 2 distinct by score
    top1 = scored_ngrams[0]
    # Check if top1 alone is strong enough (score > 2nd by 50%?)
    if len(scored_ngrams) >= 2:
        top2 = scored_ngrams[1]
        if top2[1] > top1[1] * 0.7:
            # Use two phrases
            phrase1, phrase2 = top1[0], top2[0]
            new_score = top1[1] + top2[1]
        else:
            phrase1, phrase2 = top1[0], None
            new_score = top1[1]
    else:
        phrase1, phrase2 = top1[0], None
        new_score = top1[1]
    # Rename gate: compare against old_score if exists
    if old_score is not None and new_score < old_score * rename_threshold:
        # Reject change
        return old_title_phrase1, old_score
    # Phrase presence gate: each phrase must appear in >=2 convs or months
    # We need to verify from scored_ngrams data
    ok = True
    for ph in [phrase1, phrase2]:
        if ph is None:
            continue
        # find the scored entry
        entry = next((s for s in scored_ngrams if s[0] == ph), None)
        if entry is None:
            ok = False
            break
        _, _, convs, months = entry
        if convs < 2 and months < 2:
            ok = False
            break
    if not ok:
        return old_title_phrase1, old_score
    return (phrase1, phrase2), new_score

def time_signature(chunks):
    months = [datetime.fromtimestamp(c['timestamp']).strftime('%Y-%m') for c in chunks if c['timestamp']]
    return sorted(Counter(months).items())

FORCE_KEYWORDS = {
    'Structure': ['structure', 'system', 'hierarchy', 'rule', 'constraint', 'framework', 'invariant', 'modular', 'component', 'layer'],
    'Dynamics': ['dynamic', 'change', 'feedback', 'loop', 'accumulate', 'nonlinear', 'drift', 'burst', 'transition'],
    'Selection': ['select', 'filter', 'gate', 'pressure', 'viability', 'criterion', 'ranking', 'threshold', 'survival'],
    'Memory': ['memory', 'recall', 'persistence', 'history', 'representation', 'retrieval', 'index', 'storage'],
    'Adaptation': ['adapt', 'learn', 'patch', 'self-modify', 'tune', 'evolution', 'adjust', 'refine'],
    'Coordination': ['coordinate', 'align', 'govern', 'shared', 'consensus', 'protocol', 'synchron', 'agreement']
}
def compute_force_profile(texts):
    scores = {f: 0.0 for f in FORCE_KEYWORDS}
    total = len(texts)
    if total == 0:
        return scores
    for txt in texts:
        t = txt.lower()
        for f, words in FORCE_KEYWORDS.items():
            hits = sum(1 for w in words if re.search(r'\b' + re.escape(w) + r'\b', t))
            if hits > 0:
                scores[f] += 1.0
    for f in scores:
        scores[f] /= total
    return scores

def mmr_select(chunk_embeddings, top_k=10, lambda_param=0.7):
    n = len(chunk_embeddings)
    if n <= top_k:
        return list(range(n))
    emb_norm = chunk_embeddings / np.linalg.norm(chunk_embeddings, axis=1, keepdims=True)
    sim = np.dot(emb_norm, emb_norm.T)
    norms = np.linalg.norm(chunk_embeddings, axis=1)
    first = np.argmax(norms)
    selected = [first]
    while len(selected) < top_k:
        best_score = -1
        best_idx = -1
        for i in range(n):
            if i in selected:
                continue
            sim_to_query = sim[i, selected[0]]
            sim_to_selected = max(sim[i, j] for j in selected)
            score = lambda_param * sim_to_query - (1 - lambda_param) * sim_to_selected
            if score > best_score:
                best_score = score
                best_idx = i
        selected.append(best_idx)
    return selected

def build_graph(embeddings, k=60, sim_threshold=0.72):
    n = len(embeddings)
    emb_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    sim = np.dot(emb_norm, emb_norm.T)
    edges = []
    weights = []
    for i in range(n):
        idx = np.argsort(-sim[i])[:k+1]
        for j in idx:
            if j == i:
                continue
            if sim[i, j] >= sim_threshold:
                edges.append((i, j))
                weights.append(float(sim[i, j]))
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es['weight'] = weights
    return g

def run_leiden(g, resolution=0.9):
    partition = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights=g.es['weight'], resolution_parameter=resolution)
    return partition.membership

def compute_fingerprint(idxs, chunks, embs):
    sub_embs = embs[idxs]
    centroid = np.mean(sub_embs, axis=0)
    texts = [chunks[i]['text'] for i in idxs]
    # compute scored ngrams
    scored_ngrams = score_ngrams(chunks, idxs)
    keyphrases = [ng for ng, _, _, _ in scored_ngrams[:5]]
    timesig = time_signature([chunks[i] for i in idxs]) if len(idxs) > 0 else []
    forces = compute_force_profile(texts)
    mmr_indices = mmr_select(sub_embs, top_k=min(10, len(sub_embs)))
    snippet_idxs = [idxs[i] for i in mmr_indices]
    snippets = []
    for si in snippet_idxs:
        c = chunks[si]
        snippets.append({
            'chunk_id': c['chunk_id'],
            'conv_id': c['conv_id'],
            'timestamp': c['timestamp'],
            'text': c['text'][:200] + ('...' if len(c['text']) > 200 else '')
        })
    return {
        'centroid': centroid,
        'keyphrases': keyphrases,
        'scored_ngrams': scored_ngrams,
        'time_sig': timesig,
        'forces': forces,
        'snippets': snippets,
        'size': len(idxs)
    }

def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

def should_merge(fp1, fp2, cross_edges, sizeA, sizeB, config):
    cos = np.dot(fp1['centroid'], fp2['centroid']) / (np.linalg.norm(fp1['centroid']) * np.linalg.norm(fp2['centroid']) + 1e-12)
    cond1 = cos >= config['merge_centroid_threshold']
    cond2 = jaccard(fp1['keyphrases'], fp2['keyphrases']) >= config['merge_keyphrase_threshold']
    fv1 = np.array([fp1['forces'].get(f,0) for f in FORCE_KEYWORDS])
    fv2 = np.array([fp2['forces'].get(f,0) for f in FORCE_KEYWORDS])
    fcos = np.dot(fv1, fv2) / (np.linalg.norm(fv1) * np.linalg.norm(fv2) + 1e-12)
    cond3 = fcos >= config['merge_force_threshold']
    cross_ratio = cross_edges / max(1, min(sizeA, sizeB))
    cond4 = cross_edges >= config['merge_min_cross_edges'] and cross_ratio >= config['merge_cross_ratio']
    months1 = set(m for m, _ in fp1['time_sig'])
    months2 = set(m for m, _ in fp2['time_sig'])
    cond5 = bool(months1 & months2)
    return sum([cond1, cond2, cond3, cond4, cond5]) >= 3

def perform_merge(clusters, fps, g, config):
    changed = True
    while changed:
        changed = False
        cids = list(fps.keys())
        for i in range(len(cids)):
            for j in range(i+1, len(cids)):
                c1, c2 = cids[i], cids[j]
                cross = 0
                for u in clusters[c1]:
                    for v in clusters[c2]:
                        if g.are_adjacent(u, v):
                            cross += 1
                if cross >= config['merge_min_cross_edges'] and should_merge(fps[c1], fps[c2], cross, len(clusters[c1]), len(clusters[c2]), config):
                    clusters[c1].extend(clusters[c2])
                    fps[c1] = compute_fingerprint(clusters[c1], chunks, embs)
                    del clusters[c2]
                    del fps[c2]
                    changed = True
                    break
            if changed:
                break
    return clusters, fps

def try_split(fp, idxs, embs):
    if len(idxs) < 40:
        return None
    sub_embs = embs[idxs]
    norms = np.linalg.norm(sub_embs, axis=1)
    if np.std(norms) < 1e-6:
        return None
    try:
        centroids = sub_embs[np.random.choice(len(sub_embs), 2, replace=False)]
        for _ in range(10):
            dists = np.linalg.norm(sub_embs[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            new_centroids = np.array([sub_embs[labels==k].mean(axis=0) if np.sum(labels==k)>0 else centroids[k] for k in range(2)])
            if np.allclose(centroids, new_centroids, atol=1e-6):
                break
            centroids = new_centroids
        emb_norm = sub_embs / np.linalg.norm(sub_embs, axis=1, keepdims=True)
        overall = np.mean(np.dot(emb_norm, emb_norm.T))
        intra = 0
        for k in range(2):
            subset = emb_norm[labels==k]
            if len(subset) > 1:
                intra += np.mean(np.dot(subset, subset.T))
        intra_avg = intra/2
        improvement = overall - intra_avg
        if improvement > 0.10:
            left_texts = [chunks[idxs[i]]['text'] for i in range(len(idxs)) if labels[i]==0]
            right_texts = [chunks[idxs[i]]['text'] for i in range(len(idxs)) if labels[i]==1]
            left_kp = set(compute_tfidf_keyphrases(left_texts, top_n=5))
            right_kp = set(compute_tfidf_keyphrases(right_texts, top_n=5))
            if jaccard(list(left_kp), list(right_kp)) < 0.2:
                return [idxs[labels==0].tolist(), idxs[labels==1].tolist()]
    except Exception:
        return None
    return None

def should_promote(fp, idxs, chunks, config):
    total_convs_set = set(chunks[i]['conv_id'] for i in idxs)
    total_convs = len(total_convs_set)
    # Title generation: choose top phrases with scoring
    scored_ngrams = fp['scored_ngrams']
    # Filter to only multi-word with enough spread, and apply quality blacklists
    candidate_phrases = []
    for (ng, score, convs, months) in scored_ngrams:
        if not (' ' in ng or '-' in ng):
            continue
        if convs < 1 or months < 1:
            continue
        tokens = ng.split()
        if tokens[0] in VERB_BLACKLIST:
            continue
        if any(tok in FILLER_BLACKLIST for tok in tokens):
            continue
        if any(tok in CODE_BLACKLIST for tok in tokens):
            continue
        # Require at least one noun token for quality
        if not any(tok in NOUNS for tok in tokens):
            continue
        candidate_phrases.append((ng, score, convs, months))
    if not candidate_phrases:
        return False, None, 0.0
    # Pick top 1 or 2
    top1_ng, top1_score, top1_convs, top1_months = candidate_phrases[0]
    if len(candidate_phrases) >= 2:
        top2_ng, top2_score, top2_convs, top2_months = candidate_phrases[1]
        if top2_score >= top1_score * 0.6:  # allow second phrase if reasonably strong
            phrase1, phrase2 = top1_ng, top2_ng
            combined_score = top1_score + top2_score
        else:
            phrase1, phrase2 = top1_ng, None
            combined_score = top1_score
    else:
        phrase1, phrase2 = top1_ng, None
        combined_score = top1_score
    # Conditions - comprehensive mode
    conditions = [
        fp['size'] >= config['promotion_min_size'],
        len(fp['time_sig']) >= 1,
        len(fp['snippets']) >= 4,
        sum(1 for f in fp['forces'] if fp['forces'][f] > 0.1) >= 2,
    ]
    if all(conditions):
        return True, (phrase1, phrase2), combined_score
    return False, None, 0.0

def render_note(slug, fp, cluster_id, topic_uuid, title_tuple):
    # title_tuple = (phrase1, phrase2)
    title_str = title_tuple[0] if not title_tuple[1] else f"{title_tuple[0]} / {title_tuple[1]}"
    forces = [f for f, score in sorted(fp['forces'].items(), key=lambda x: -x[1]) if score > 0.1][:3]
    keyphs = fp['keyphrases'][:5]
    claim = f"Cluster emerges around: {', '.join(keyphs)}."
    conv_counts = Counter()
    selected = []
    for sn in fp['snippets']:
        if conv_counts[sn['conv_id']] >= 2:
            continue
        selected.append(sn)
        conv_counts[sn['conv_id']] += 1
        if len(selected) >= 10:
            break
    times = set(sn['timestamp'] for sn in selected if sn['timestamp'])
    if len(times) < 2 and len(fp['snippets']) >= 6:
        for sn in fp['snippets']:
            if sn in selected:
                continue
            if sn['timestamp'] not in times:
                selected.append(sn)
                break
    evidence_lines = []
    for sn in selected[:10]:
        dt = datetime.fromtimestamp(sn['timestamp']).strftime('%Y-%m-%d') if sn['timestamp'] else 'unknown'
        evidence_lines.append(f"> {sn['text']}\n- conv:{sn['conv_id']} • {dt} • chunk:{sn['chunk_id']}")
    evidence = "\n\n".join(evidence_lines)
    edges = "- Needs edges review"
    near = "- See _candidates for related clusters"
    timeline = ", ".join(f"{m}:{c}" for m, c in fp['time_sig'][:5])
    # Serialize centroid as JSON list
    centroid_list = fp['centroid'].tolist() if isinstance(fp['centroid'], np.ndarray) else list(fp['centroid'])
    template = f"""---
cluster_id: {cluster_id}
topic_uuid: {topic_uuid}
centroid: {json.dumps(centroid_list)}
forces: {json.dumps(forces)}
created: {datetime.now().strftime('%Y-%m-%d')}
updated: {datetime.now().strftime('%Y-%m-%d')}
confidence: medium
---

# {title_str}

## Claim
{claim}

## Key Points
{chr(10).join(f'- {kp}' for kp in keyphs)}

## Evidence
{evidence}

## Edges
{edges}

## Near Topics
{near}

## Timeline
- {timeline}
"""
    return template

def main():
    # === DIAGNOSTIC: spaCy model check ===
    print("=== spaCy Diagnostic ===")
    if HAS_SPACY:
        print(f"Model: en_core_web_sm")
        print(f"Pipeline: {NLP.pipe_names}")
        test_doc = NLP("pain job openclaw chronic pain relationship SQL Server Power BI")
        print("\nToken POS tags:")
        for tok in test_doc:
            print(f"  {tok.text:15s} pos={tok.pos_}, tag={tok.tag_}")
        print("\nNoun chunks (phrase | root | root.pos):")
        for chunk in test_doc.noun_chunks:
            print(f"  {chunk.text:20s} | {chunk.root.text:10s} | {chunk.root.pos_}")
    else:
        print("spaCy NOT available!")
    print("\n" + "="*50 + "\n")
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='alexandria.yaml')
    parser.add_argument('--max-docs', type=int, default=None, help='Max conversation files to sample (default: all available)')
    parser.add_argument('--windows-cap', type=int, default=150000, help='Total windows to generate (cap)')
    parser.add_argument('--windows-per-doc', type=int, default=50, help='Max windows per conversation file')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--topic-floor-k', type=int, default=None, help='Enforce minimum number of promoted topics (0 = disabled; overrides config)')
    parser.add_argument('--output-dir', type=str, default=None, help='Directory to write all outputs; if None, writes to library/wiki/')
    args = parser.parse_args()

    # Setup output directories
    output_base = Path(args.output_dir) if args.output_dir else Path('library/wiki')
    core_dir = output_base / 'hybrid_core_all'
    topics_dir = output_base / 'topics'
    print(f"[CONFIG] config={args.config}, max_docs={args.max_docs}, windows_cap={args.windows_cap}, windows_per_doc={args.windows_per_doc}, seed={args.seed}")
    global config, chunks, embs
    config = load_config(args.config)
    # Override topic_floor_k if CLI arg provided
    if args.topic_floor_k is not None:
        config['topic_floor_k'] = args.topic_floor_k
    corpus_dir = '/home/crepe10o/.openclaw/workspace/library/raw/corpus'
    # Determine max_docs: if not set, use all files
    all_files = [f for f in os.listdir(corpus_dir) if f.endswith('.txt')]
    total_corpus_files = len(all_files)
    max_docs = args.max_docs if args.max_docs is not None else total_corpus_files
    if args.max_docs is None:
        print(f"[GUARD] max_docs not specified → using all corpus files ({total_corpus_files})")
    else:
        print(f"[GUARD] max_docs explicitly set to {max_docs}")
    print("Sampling conversations...")
    chunks = sample_conversations(corpus_dir, max_docs=max_docs, max_windows_per_doc=args.windows_per_doc, total_cap=args.windows_cap, seed=args.seed)
    n_windows = len(chunks)
    print(f"Sampled {n_windows} windows")
    # Guardrail: Minimum windows sanity check
    MIN_WINDOWS_FOR_CAP = 5000
    if args.windows_cap >= 10000 and n_windows < MIN_WINDOWS_FOR_CAP:
        print(f"[GUARD] FAIL: Cap {args.windows_cap} but only {n_windows} windows generated. Likely max_docs too low or filters too aggressive.")
        print(f"[GUARD] Increase max_docs (current {max_docs}) or check is_low_info filter rate.")
        sys.exit(1)
    # Write run stats
    run_stats = {
        'corpus_total_files': total_corpus_files,
        'max_docs_used': max_docs,
        'windows_cap': args.windows_cap,
        'windows_per_doc': args.windows_per_doc,
        'windows_generated': n_windows,
        'seed': args.seed,
        'timestamp': datetime.now().isoformat(),
    }
    stats_path = output_base / 'run_stats.json'
    os.makedirs(stats_path.parent, exist_ok=True)
    with open(stats_path, 'w') as f:
        json.dump(run_stats, f, indent=2)
    print(f"[STATS] Wrote {stats_path}")
    if len(chunks) == 0:
        print("No chunks found.")
        return
    texts = [c['text'] for c in chunks]
    print("Computing embeddings...")
    embs = compute_embeddings(texts)
    print("Building graph...")
    g = build_graph(embs, k=config['k'], sim_threshold=config['edge_sim_threshold'])
    print(f"Graph nodes: {g.vcount()}, edges: {g.ecount()}")
    print("Clustering (Leiden)...")
    membership = run_leiden(g, resolution=config['leiden_resolution'])
    n_raw = len(set(membership))
    print(f"Raw clusters: {n_raw}")
    clusters = defaultdict(list)
    for idx, cid in enumerate(membership):
        clusters[cid].append(idx)
    # Fingerprints
    fps = {}
    for cid, idxs in clusters.items():
        fps[cid] = compute_fingerprint(idxs, chunks, embs)
    # Merge
    print("Merging...")
    clusters, fps = perform_merge(clusters, fps, g, config)
    print(f"Clusters after merge: {len(clusters)}")
    # Split
    final_clusters = {}
    final_fps = {}
    print("Splitting blobs...")
    for cid, idxs in list(clusters.items()):
        try:
            split = try_split(fps[cid], idxs, embs)
        except Exception as e:
            print(f"Split error on cluster {cid}: {e}")
            split = None
        if split:
            for sub_idxs in split:
                new_cid = f"{cid}_{len(final_clusters)}"
                final_clusters[new_cid] = sub_idxs
                final_fps[new_cid] = compute_fingerprint(sub_idxs, chunks, embs)
        else:
            final_clusters[cid] = idxs
            final_fps[cid] = fps[cid]
    print(f"Clusters after split: {len(final_clusters)}")
    # Global IDF blacklist: ngrams that appear in >15% of clusters
    cluster_ngram_sets = {}
    for cid, fp in final_fps.items():
        scored = fp.get('scored_ngrams', [])
        cluster_ngram_sets[cid] = set(ng for ng, _, _, _ in scored)
    total_clusters = len(final_clusters)
    global_counts = Counter()
    for cid, ngset in cluster_ngram_sets.items():
        for ng in ngset:
            global_counts[ng] += 1
    blacklist_threshold = int(0.15 * total_clusters)
    global_blacklist = {ng for ng, cnt in global_counts.items() if cnt > blacklist_threshold}
    print(f"Global n-gram blacklist: {len(global_blacklist)} items (threshold >{blacklist_threshold} clusters)")
    # Filter fingerprints' scored_ngrams by blacklist, recompute candidate phrases
    for cid, fp in final_fps.items():
        filtered = [(ng, score, convs, months) for (ng, score, convs, months) in fp['scored_ngrams'] if ng not in global_blacklist]
        fp['scored_ngrams'] = sorted(filtered, key=lambda x: -x[1])
    # Promotion with title choice and score tracking
    promoted = {}
    candidates = {}
    for cid, idxs in final_clusters.items():
        fp = final_fps[cid]
        ok, title_tuple, score = should_promote(fp, idxs, chunks, config)
        if ok:
            promoted[cid] = (fp, title_tuple, score)
        else:
            candidates[cid] = fp
    print(f"Promoted: {len(promoted)}, Candidates: {len(candidates)}")

    # --- Topic Floor: enforce minimum number of promoted topics if enabled ---
    topic_floor_k = config.get('topic_floor_k', 0)
    if topic_floor_k > 0 and len(promoted) < topic_floor_k:
        # Gather candidates that meet all conditions except size
        almost_ok = []
        for cid, fp in candidates.items():
            idxs = final_clusters[cid]
            # Check other conditions without size
            other_ok = (
                len(fp['time_sig']) >= 1 and
                len(fp['snippets']) >= 4 and
                sum(1 for f in fp['forces'] if fp['forces'][f] > 0.1) >= 2
            )
            if other_ok:
                almost_ok.append((cid, fp, idxs))
        # Sort by cluster size descending to promote the largest ones first
        almost_ok.sort(key=lambda x: len(final_clusters[x[0]]), reverse=True)
        needed = topic_floor_k - len(promoted)
        print(f"[Floor] Need {needed} more topics to reach floor={topic_floor_k}. Candidates: {len(almost_ok)}")
        promoted_cnt_before = len(promoted)
        for cid, fp, idxs in almost_ok[:needed]:
            # Temporarily lower min_size to 1 (or 0) to bypass size check
            old_min = config['promotion_min_size']
            config['promotion_min_size'] = 1
            ok, title_tuple, score = should_promote(fp, idxs, chunks, config)
            config['promotion_min_size'] = old_min
            if ok:
                promoted[cid] = (fp, title_tuple, score)
                del candidates[cid]
        print(f"[Floor] Promoted additional {len(promoted) - promoted_cnt_before} topics; total now {len(promoted)}")
    # ---------------------------------------------------------------

    # Retitle step: generate cleaner titles
    title_survivors = perform_retitling(promoted, final_clusters, final_fps, chunks, embs, wiki_dir=topics_dir)
    # --- Three-Layer Ontology Classification ---
    wiki_dir = topics_dir
    HARD_TOOL_TOKENS = {
        'ssl','api','url','json','sql','python','module','function','eda','folder','version','powerpoint',
        'matrix','lstm','https','code','error','server','row','column','grid','step','click','input','field',
        'link','image','client','server','serveur','slidesgpt','codex'
    }
    HEALTH_TOKENS = {'pain','nervous','health','brain','mind','memory','symptom','dysfunction','chronic','pelvic','floor','body'}
    LIFE_TOKENS = {'job','contract','money','relationship','identity','family','politics','study','loneliness','stake','debate','regime','protocol','birth','rate'}

    def compute_token_hits(text):
        tokens = re.findall(r'\b\w[\w-]*\w\b', text.lower())
        hits = 0
        hits += sum(1 for t in tokens if t in HARD_TOOL_TOKENS)
        hits += sum(1 for t in tokens if t in HEALTH_TOKENS)
        hits += sum(1 for t in tokens if t in LIFE_TOKENS)
        return hits

    layer_assignments = {}  # slug -> {'type':..., 'reason':...}
    core_entries = []
    project_entries = []
    concept_entries = []
    for display_title, (cid, fp, title_tuple, score) in title_survivors.items():
        # fetch registry entry to get slug after we build registry below? We need slug first. We'll build temporary mapping.
        # We'll compute slug here
        if title_tuple[1]:
            slug_base = f"{title_tuple[0]}-{title_tuple[1]}"
        else:
            slug_base = title_tuple[0]
        slug = re.sub(r'[^a-z0-9]+', '-', slug_base.lower()).strip('-')[:50] + f"-c{cid}"
        # Features
        idxs = final_clusters[cid]
        # months and conversations
        months_count = len(fp['time_sig'])
        convs_set = set(chunks[i]['conv_id'] for i in idxs)
        conversations_count = len(convs_set)
        cluster_size = len(idxs)
        centroid_cohesion = float(np.mean([np.dot(embs[i], fp['centroid']) / (np.linalg.norm(embs[i])*np.linalg.norm(fp['centroid'])+1e-12) for i in idxs])) if idxs else 0.0
        # Token hits in title + top 3 snippets
        text_for_hits = display_title + ' ' + ' '.join([s['text'] for s in fp['snippets'][:3]])
        hits = compute_token_hits(text_for_hits)
        # separate counts
        tokens = re.findall(r'\b\w[\w-]*\w\b', text_for_hits.lower())
        tool_hits = sum(1 for t in tokens if t in HARD_TOOL_TOKENS)
        health_life_hits = sum(1 for t in tokens if t in HEALTH_TOKENS or t in LIFE_TOKENS)
        tool_anchor_score = min(1.0, tool_hits / 6.0)
        identity_score = min(1.0, health_life_hits / 6.0)
        # Check hard tool tokens in title (strip punctuation, normalize)
        title_tokens = set(re.findall(r'\b\w[\w-]*\w\b', display_title.lower()))
        title_has_tool_token = any(t in HARD_TOOL_TOKENS for t in title_tokens)
        # Check for implementation artifact indicators (URL/code already filtered but check title)
        implementation_artifact = any(tok in {'code','error','api','ssl','python','json','sql','folder','version','powerpoint','matrix','lstm','url','https'} for tok in title_tokens)

        reason_parts = []
        # Apply Core rules (relaxed)
        if ((months_count >= 2 or conversations_count >= 2) and identity_score >= 0.16 and
            tool_anchor_score <= 0.30 and not title_has_tool_token and not implementation_artifact):
            assigned_type = 'core'
            reason_parts.append(f"months={months_count}, convs={conversations_count}")
            reason_parts.append(f"identity_score={identity_score:.2f}")
            reason_parts.append(f"tool_anchor_score={tool_anchor_score:.2f}")
        elif tool_anchor_score >= 0.50 or title_has_tool_token or implementation_artifact or 'server' in title_tokens or 'image' in title_tokens or 'field' in title_tokens or 'step' in title_tokens:
            assigned_type = 'project'
            reason_parts.append(f"tool_anchor_score={tool_anchor_score:.2f}")
            if title_has_tool_token:
                reason_parts.append("title_has_tool_token")
            if implementation_artifact:
                reason_parts.append("implementation_artifact")
        elif cluster_size <= 9 and months_count <= 2 and centroid_cohesion >= 0.40:
            assigned_type = 'concept'
            reason_parts.append(f"size={cluster_size}, cohesion={centroid_cohesion:.2f}")
        else:
            # Default to project for safety
            assigned_type = 'project'
            reason_parts.append("default_project")
        reason = '; '.join(reason_parts)
        layer_assignments[slug] = {'type': assigned_type, 'reason': reason, 'cid': cid, 'display_title': display_title, 'cluster_data': {
            'months': months_count, 'conversations': conversations_count, 'size': cluster_size,
            'cohesion': centroid_cohesion, 'tool_anchor_score': tool_anchor_score, 'identity_score': identity_score
        }}
        if assigned_type == 'core':
            core_entries.append({'slug': slug, 'title': display_title, 'cid': cid, 'reason': reason, **layer_assignments[slug]['cluster_data']})
        elif assigned_type == 'project':
            project_entries.append({'slug': slug, 'title': display_title, 'cid': cid, 'reason': reason})
        else:
            concept_entries.append({'slug': slug, 'title': display_title, 'cid': cid, 'reason': reason, **layer_assignments[slug]['cluster_data']})

    # Update registry with type field after we build it (we'll create registry after classification)
    # Write core/projects/concepts indexes
    with open(os.path.join(wiki_dir, '_core.md'), 'w') as f:
        f.write("# Core (Structural)\n\n")
        f.write(f"Count: {len(core_entries)}\n\n")
        for entry in sorted(core_entries, key=lambda x: x['title']):
            f.write(f"- [[{entry['slug']}]] - {entry['title']} (CID {entry['cid']})\n")
            f.write(f"  - **Why Core:** {entry['reason']}\n")
            # top 3 central snippets
            idxs = final_clusters[entry['cid']]
            win_sims = []
            for i in idxs:
                emb = embs[i]
                v1 = emb; v2 = final_fps[entry['cid']]['centroid']
                cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
                win_sims.append((i, cos))
            win_sims.sort(key=lambda x: -x[1])
            for i, sim in win_sims[:3]:
                c = chunks[i]
                snippet_text = c['text'][:150].replace('\n',' ')
                dt = datetime.fromtimestamp(c['timestamp']).strftime('%Y-%m-%d') if c['timestamp'] else 'unknown'
                f.write(f"    - [{sim:.2f}] {snippet_text} (conv:{c['conv_id']} {dt})\n")
            f.write("\n")
    with open(os.path.join(wiki_dir, '_projects.md'), 'w') as f:
        f.write("# Projects\n\n")
        f.write(f"Count: {len(project_entries)}\n\n")
        for entry in sorted(project_entries, key=lambda x: x['title']):
            f.write(f"- [[{entry['slug']}]] - {entry['title']} (CID {entry['cid']})\n")
            f.write(f"  - **Type reason:** {entry['reason']}\n\n")
    with open(os.path.join(wiki_dir, '_concepts.md'), 'w') as f:
        f.write("# Micro-Concepts\n\n")
        f.write(f"Count: {len(concept_entries)}\n\n")
        for entry in sorted(concept_entries, key=lambda x: x['title']):
            f.write(f"- [[{entry['slug']}]] - {entry['title']} (CID {entry['cid']})\n")
            f.write(f"  - **Type reason:** {entry['reason']}; size={entry['size']}, cohesion={entry['cohesion']:.2f}\n\n")

    # Build registry from title_survivors but include type
    registry = {}
    for display_title, (cid, fp, title_tuple, score) in title_survivors.items():
        # compute slug (must match above)
        if title_tuple[1]:
            slug_base = f"{title_tuple[0]}-{title_tuple[1]}"
        else:
            slug_base = title_tuple[0]
        slug = re.sub(r'[^a-z0-9]+', '-', slug_base.lower()).strip('-')[:50] + f"-c{cid}"
        assign = layer_assignments.get(slug, {'type': 'project', 'reason': 'no info'})
        topic_uuid = str(uuid.uuid4())
        registry[topic_uuid] = {
            'cluster_id': cid,
            'slug': slug,
            'title': display_title,
            'title_history': [{'at': datetime.now().isoformat(), 'title': display_title}],
            'created': datetime.now().isoformat(),
            'updated': datetime.now().isoformat(),
            'type': assign['type'],
            'type_reason': assign['reason']
        }
        # Write note file
        note = render_note(slug, fp, cluster_id=cid, topic_uuid=topic_uuid, title_tuple=title_tuple)
        note_path = os.path.join(wiki_dir, f'{slug}.md')
        with open(note_path, 'w') as nf:
            nf.write(note)

    # Save registry
    registry_dir = os.path.join(wiki_dir, 'registry')
    os.makedirs(registry_dir, exist_ok=True)
    registry_path = os.path.join(registry_dir, 'topics.json')
    with open(registry_path, 'w') as f:
        json.dump(registry, f, indent=2)

    # Build hybrid core bundle (entities, events, claims, windows, edges)
    print("\n=== Building Hybrid Core Bundle ===")
    hybrid_dir = core_dir
    os.makedirs(hybrid_dir, exist_ok=True)
    graph_dir = os.path.join(hybrid_dir, 'graph')
    os.makedirs(graph_dir, exist_ok=True)

    # === WINDOWS: Extract raw traces ===
    print("Extracting windows...")
    windows_dict = {}
    windows_list = []
    for idx, chunk in enumerate(chunks):
        win_id = f"win_{idx}"
        window_data = {
            'window_id': win_id,
            'conv_id': chunk['conv_id'],
            'timestamp': chunk['timestamp'],
            'date': datetime.fromtimestamp(chunk['timestamp']).strftime('%Y-%m-%d') if chunk['timestamp'] else 'unknown',
            'text_hash': hashlib.sha256(chunk['text'].encode('utf-8')).hexdigest()[:12],
            'text': chunk['text'][:500],  # truncated
            'chunk_id': chunk['chunk_id']
        }
        windows_dict[win_id] = window_data
        windows_list.append(window_data)
    # Write windows.jsonl
    with open(os.path.join(graph_dir, 'windows.jsonl'), 'w') as f:
        for w in windows_list:
            f.write(json.dumps(w) + '\n')
    print(f"  Windows: {len(windows_list)}")

    # Temporal slicing: optionally keep only recent windows
    if config.get('temporal_slicing', False):
        years_keep = config.get('temporal_slice_years', 2)
        cutoff_year = datetime.now().year - years_keep
        before = len(windows_dict)
        windows_dict = {wid: w for wid, w in windows_dict.items()
                        if w['date'] != 'unknown' and int(w['date'][:4]) >= cutoff_year}
        # Also filter windows_list to match
        windows_list = [w for w in windows_list if w['window_id'] in windows_dict]
        after = len(windows_dict)
        print(f"  Temporal slicing (years>={years_keep}): kept {after} windows, dropped {before-after}")
        # Overwrite windows.json with sliced set
        with open(os.path.join(graph_dir, 'windows.jsonl'), 'w') as f:
            for w in windows_list:
                f.write(json.dumps(w) + '\n')

    # === ENTITIES: Canonicalize from snippets ===
    print("Extracting entities...")
    entity_key_to_id = {}
    entities_dict = {}
    entity_counter = 0

    def normalize_entity_name(name):
        name = name.lower().strip()
        name = re.sub(r'[^a-z0-9\s]', '', name)
        name = re.sub(r'\s+', ' ', name).strip()
        return name

    ENTITY_KIND_HINTS = {
        'pain': 'health',
        'nervous': 'health',
        'brain': 'health',
        'system': 'concept',
        'model': 'tech',
        'code': 'tech',
        'project': 'project',
        'regime': 'concept',
        'protocol': 'concept',
        'memory': 'concept',
        'invariant': 'concept',
        'structure': 'concept',
        'dynamics': 'concept',
        'selection': 'concept',
        'adaptation': 'concept',
        'coordination': 'concept',
        'job': 'life',
        'contract': 'life',
        'money': 'life',
        'relationship': 'life',
        'identity': 'life',
        'family': 'life',
        'politics': 'life',
        'study': 'life',
        'loneliness': 'life',
        'stake': 'life',
        'debate': 'life',
        'birth': 'life',
        'rate': 'life',
        'ssl': 'tech',
        'api': 'tech',
        'url': 'tech',
        'json': 'tech',
        'sql': 'tech',
        'python': 'tech',
        'module': 'tech',
        'function': 'tech',
        'eda': 'tech',
        'folder': 'tech',
        'version': 'tech',
        'powerpoint': 'tech',
        'matrix': 'tech',
        'lstm': 'tech',
        'https': 'tech',
        'error': 'tech',
        'server': 'tech',
        'row': 'tech',
        'column': 'tech',
        'grid': 'tech',
        'step': 'tech',
        'click': 'tech',
        'input': 'tech',
        'field': 'tech',
        'link': 'tech',
        'image': 'tech',
        'client': 'tech',
        'serveur': 'tech',
        'slidesgpt': 'tech',
        'codex': 'tech',
        'certificate': 'tech',
        'certificat': 'tech',
        'tls': 'tech',
        'openssl': 'tech',
        'private key': 'tech',
        'public key': 'tech',
        'ca': 'tech',
        'chain': 'tech',
        'validation': 'tech',
        'verify': 'tech',
        'handshake': 'tech',
        'cipher': 'tech',
        'encryption': 'tech',
        'decryption': 'tech',
        'hash': 'tech',
        'signature': 'tech',
        'nonce': 'tech',
        'session': 'tech',
        'ticket': 'tech',
        'renew': 'tech',
        'revoke': 'tech',
        'pki': 'tech',
        'x509': 'tech',
        'csr': 'tech',
        'der': 'tech',
        'pem': 'tech',
        'pfx': 'tech',
        'pkcs': 'tech'
    }

    TECH_TOKENS = set([
        'code','data','api','server','client','request','response','error','log','file','folder','path','directory',
        'project','repo','branch','commit','merge','push','pull','deploy','build','test','debug','performance',
        'metric','latency','throughput','capacity','storage','disk','memory','cpu','gpu','cache','queue','topic',
        'cluster','category','tag','label','note','document','page','link','graph','node','edge','vertex','weight',
        'distance','similarity','cosine','embedding','vector','dimension','feature','label','target','train','fit',
        'predict','inference','training','validation','test','accuracy','precision','recall','f1','loss','gradient',
        'descent','optimizer','learning_rate','epoch','batch','dataset','dataloader','augmentation','preprocessing',
        'normalization','standardization','scaling','encoding','decoding','encryption','decryption','key','value',
        'pair','map','reduce','filter','sort','search','query','index','lookup','cache','hit','miss','eviction','ttl',
        'timeout','retry','backoff','circuit','breaker','rate_limit','quota','throttle','priority','scheduler','worker',
        'thread','process','async','await','promise','future','callback','event','listener','handler','middleware',
        'pipeline','stage','step','phase','task','job','workflow','orchestration','deployment','release','version',
        'rollback','rollout','monitor','alert','dashboard','report','log','trace','span','metric','counter','gauge',
        'histogram','summary','tag','dimension','label','annotation','comment','review','approval','reject','merge',
        'conflict','resolution','diff','patch','commit','push','pull','fetch','clone','fork','branch','tag','release',
        'changelog','documentation','readme','license','terms','policy','privacy','security','auth','login','logout',
        'register','profile','settings','preferences','theme','dark','light','font','color','size','layout','grid',
        'list','table','card','modal','dropdown','menu','button','input','field','form','submit','reset','validate',
        'sanitize','escape','encrypt','decrypt','hash','salt','pepper','token','cookie','session','cache','localstorage',
        'sessionstorage','indexeddb','sqlite','postgres','mysql','mongodb','redis','elastic','kafka','rabbitmq','sqs',
        'sns','cloud','aws','azure','gcp','docker','kubernetes','helm','terraform','ansible','puppet','chef','jenkins',
        'gitlab','github','bitbucket','s3','ec2','lambda','fargate','eks','gke','aks','vpc','subnet','gateway','firewall',
        'acl','role','permission','policy','bucket','object','blob','file','directory','path','url','uri','endpoint',
        'port','socket','tcp','udp','http','https','ssh','ssl','tls','certificate','key','pem','der','p12','jwt','oidc',
        'saml','ldap','oauth','openid','connect','authorize','authenticate','identity','user','admin','group','team',
        'org','organization','account','billing','invoice','payment','subscription','plan','free','paid','enterprise',
        'support','ticket','chat','email','sms','push','notification','badge','score','level','rank','achievement','quest',
        'mission','goal','objective','task','item','inventory','shop','cart','checkout','order','product','category',
        'collection','variant','sku','price','discount','coupon','tax','shipping','address','contact','phone','email',
        'name','first','last','full','username','password','secret','api_key','access_token','refresh_token','client_id',
        'client_secret','redirect_uri','scope','claim','resource'
    ])

    HEALTH_TOKENS = set([
        'pain','body','health','brain','mind','memory','learning','symptom','dysfunction','chronic','pelvic','floor',
        'nervous','epidural','inflammation','immune','autoimmune','allergy','disease','illness','disorder','healing',
        'healthy','symptoms','stressed','imbalance','coordination','stress-test','minds','nutrition'
    ])

    LIFE_TOKENS = set([
        'job','contract','money','relationship','identity','family','politics','study','loneliness','stake','debate',
        'regime','protocol','birth','rate','career','education','friendship','love','dating','marriage','divorce',
        'parenting','children','housing','transportation','food','clothing','leisure','vacation','hobby','passion',
        'purpose','meaning','fulfillment','happiness','joy','sadness','anger','fear','anxiety','depression','stress',
        'trauma','abuse','survival','safety','security','freedom','rights','justice','fairness','power','influence',
        'status','prestige','recognition','fame','legacy','death','grief','loss','healing','recovery','growth',
        'working','lease','evolution','transition','changed','meeting','boss','manager','development','revolution','revolutionary'
    ])

    # Generic words that are not meaningful entities (high-frequency functional words)
    GENERIC_BLACKLIST = set([
        # Original set
        'often','make','part','carry','promise','future','possible','appreciate','temporary','things','life',
        'really','just','like','well','much','many','some','any','all','every','each','few','more','most',
        'other','some','such','only','own','same','different','good','bad','better','worse','best','worst',
        'high','low','big','small','large','little','new','old','young','early','late','first','last','next',
        'previous','long','short','far','near','deep','shallow','strong','weak','light','heavy','soft','hard',
        'clear','certain','sure','true','false','right','wrong','positive','negative','increase','decrease',
        'grow','shrink','expand','contract','start','stop','begin','end','open','close','up','down','in','out',
        'on','off','over','under','again','still','yet','always','never','sometimes','usually','generally',
        'probably','maybe','perhaps','certainly','definitely','absolutely','exactly','precisely','roughly',
        'about','around','approximately','almost','nearly','quite','very','too','so','such','rather','enough',
        # High-frequency from corpus analysis (base forms)
        'act','use','com','ant','ive','per','real','now','feel','ill','exact','ever','way','see','red',
        'don','que','app','able','need','time','even','age','work','peopl','people','pen','sense','answer',
        'want','get','tell','ask','think','know','find','give','take','put','come','go','look','keep',
        'let','call','try','help','talk','turn','seem','become','leave','hand','point','play',
        'run','move','place','sit','stand','lie','bring','hold','mean','set','hear','watch','read',
        'write','speak','listen','explain','describe','show','say','reply','agree',
        'disagree','believe','understand','realize','notice','recognize','remember','forget','learn','teach',
        # Verb forms (s, ing, ed) of common generic verbs
        'makes','making','made','used','using','does','doing','did','done','getting','got','gotten',
        'giving','gave','given','taking','took','taken','putting','put','coming','came','come',
        'going','went','gone','looking','looked','look','keeping','kept','keep','letting','let',
        'calling','called','call','trying','tried','try','helping','helped','help','talking','talked','talk',
        'turning','turned','turn','seeming','seemed','seem','feeling','felt','becoming','became','become',
        'leaving','left','leave','bringing','brought','bring','holding','held','hold','meaning','meant','mean',
        'setting','set','showing','showed','shown','said','says','saying','told','tells','telling',
        # Additional common generic words observed
        'actual','son','clean','dont','something','than','everything','perfect','sign','rate','question',
        'system','ill','ant','que','pen','able','feels','needs','works','uses','acts','sees','gets',
        # Pronouns and determiners that might slip through
        'something','nothing','anyone','anybody','someone','somebody','everyone','everybody','anywhere',
        'somewhere','anyhow','somehow',
        # Additional borderline from recent runs
        'ones','hes','doesn','without','lot','been','dne','didnt','doesnt','didn','was','were','is','are',
        'wasnt','werent','isnt','arent','has','have','had','having','could','should','would','might','must',
        'cannot','couldnt','shouldnt','wouldnt','mightnt','mustnt','shall','will','shall','may'
    ])

    # Common adjectives that should not be entities (dynamic noise filter)
    ADJECTIVE_BLACKLIST = set([
        'accurate','accelerated','actual','appropriate','available','average','balanced','basic',
        'complete','complex','concerned','consistent','correct','current','dangerous','decent',
        'deliberate','deliberately','detailed','different','diverse','divided','double','dynamic',
        'each','early','easier','easy','educational','effective','efficient','elaborate',
        'else','emotional','essential','eventual','every','everyday','exact','excellent','existing',
        'experimental','explained','explaining','fast','final','fine','finer','first','following',
        'forceful','foreign','formal','free','frequent','fresh','full','fully','functional',
        'general','good','greater','greatest','healthy','higher','highest','honest','identical',
        'immediate','important','impossible','incredible','incremental','indirect','individual',
        'informal','informative','initial','innovative','intense','interactive','interesting',
        'internal','international','key','known','large','larger','largest','latest','leading',
        'learned','less','likely','limited','logical','long','longer','lowest','made','main',
        'major','many','maximum','mean','meaningful','measurable','medical','medium','memorable',
        'mental','minimal','minimum','minor','modern','modest','more','most','multiple','natural',
        'near','nearby','necessary','negative','newest','next','nice','normal','novel','numerous',
        'objective','obvious','odd','official','ongoing','open','operational','optimal','ordinary',
        'organic','original','particular','past','perfect','persistent','personal','physical',
        'planned','political','positive','possible','potential','powerful','practical','precise',
        'preferred','present','previous','primary','prime','principal','productive','professional',
        'profitable','profound','progress','proper','proposed','protected','psychological','public',
        'pure','quick','quiet','rare','ready','real','realistic','reasonable','recent','reduced',
        'related','relative','relevant','reliable','remarkable','required','resulting','rich',
        'richer','rising','rough','round','safe','same','satisfactory','scientific','secondary',
        'seeking','seems','selected','separate','serious','several','shared','significant','similar',
        'simple','simpler','simplest','simultaneous','single','slight','slow','small','smaller',
        'smart','smooth','social','soft','solid','some','specific','standard','steady','strange',
        'strategic','strong','stronger','strongest','stuck','subject','successful','sufficient',
        'suitable','super','superior','sure','surprised','surprising','sustainable','sweet',
        'symbolic','tactical','technical','temporary','tentative','terrible','terrific','thermal',
        'thin','thinly','thorough','thread','threatening','tight','tiny','top','topical','total',
        'tough','traditional','tricky','true','typical','unique','universal','unknown','upper',
        'urgent','used','usual','valid','valuable','various','vast','vertical','viable','vital',
        'warm','weaker','weekly','weird','welcome','well','whole','wide','widespread','wild',
        'wise','wonderful','wondrous','won','wooden','workable','working','worldwide','woven',
        'written','wrong'
    ])

    # Track entity frequency across windows for filtering
    entity_window_counts = Counter()

    # Helper: extract candidate entities using spaCy noun phrases + token fallback
    def extract_candidate_entities(text):
        """Extract potential entity phrases from text using spaCy or regex fallback"""
        candidates = set()
        if HAS_SPACY:
            try:
                doc = NLP(text[:10000])  # limit length for speed
                # Extract noun chunks (noun phrases)
                for chunk in doc.noun_chunks:
                    # Clean and filter
                    phrase = chunk.text.strip()
                    if len(phrase) < 2:
                        continue
                    # Skip if contains pronouns or determiners only
                    if all(tok.pos_ in ('PRON', 'DET') for tok in chunk):
                        continue
                    # Keep root noun (lemma) and full phrase
                    root = chunk.root.lemma_.lower()
                    candidates.add(root)
                    if len(phrase.split()) <= 3:  # keep short phrases
                        candidates.add(phrase.lower())
                # Also extract proper nouns and common nouns (lemmatized)
                for tok in doc:
                    if tok.pos_ in ('PROPN', 'NOUN') and not tok.is_stop:
                        candidates.add(tok.lemma_.lower())
            except Exception as e:
                # Fallback to regex on error
                pass
        # Fallback: simple token extraction (existing method)
        if not candidates:
            tokens = re.findall(r'\b\w[\w\-]*\w\b', text)
            for tok in tokens:
                if len(tok) >= 3:
                    candidates.add(tok.lower())
        return candidates

    # Iterate over promoted clusters to extract entities from snippets
    for cid, (fp, title_tuple, score) in promoted.items():
        idxs = final_clusters[cid]
        # Take top 5 snippets for extraction
        snippet_idxs = idxs  # use all snippets in cluster for entity extraction
        window_ids_in_cluster = set()
        for i in snippet_idxs:
            chunk = chunks[i]
            text = chunk['text']
            win_id = f"win_{i}"
            window_ids_in_cluster.add(win_id)

            # Extract candidate entities using spaCy noun phrases or fallback
            candidates = extract_candidate_entities(text)

            for tok in candidates:
                tok_lower = tok.lower()
                if len(tok) < 2:  # spaCy may produce single chars
                    continue
                if tok_lower in STOPWORDS:
                    continue
                if tok_lower in CODE_BLACKLIST:
                    continue
                if tok_lower in ADJECTIVE_BLACKLIST:
                    continue
                if tok_lower in GENERIC_BLACKLIST:
                    continue
                if tok_lower in TIER_B_PHRASES:
                    continue

                # === NEW FILTER: Length + Allowlist + POS-based ===
                # Allowlist for important short entities (anchors + core tech)
                SHORT_ALLOWLIST = {
                    'openclaw', 'pain', 'job', 'boss', 'sql', 'server', 'power', 'bi', 'api',
                    'cpu', 'gpu', 'ram', 'ssh', 'ssl', 'tls', 'json', 'csv', 'http', 'https',
                    'python', 'openai', 'github', 'git', 'docker', 'kubernetes', 'aws', 'gcp',
                    'azure', 'rest', 'graphql', 'grpc', 'ftp', 'tcp', 'udp', 'dns', 'dhcp',
                    'smtp', 'pop3', 'imap', 'ldap', 'kerberos', 'oauth', 'jwt', 'saml', 'oidc',
                    'cors', 'csrf', 'xss', 'sqlite', 'elastic', 'kibana', 'grafana', 'prometheus',
                    'nginx', 'apache', 'iis', 'tomcat', 'jenkins', 'gitlab', 'bitbucket', 's3',
                    'ec2', 'lambda', 'fargate', 'eks', 'gke', 'aks', 'vpc', 'subnet', 'firewall',
                    'acl', 'iam', 'rbac', 'cert', 'key', 'token', 'nonce', 'iv', 'aes', 'rsa',
                    'ecc', 'sha', 'md5', 'hmac', 'pbkdf2', 'bcrypt', 'argon2', 'scrypt', 'paseto',
                    'macaroon', 'opaque', 'chronic', 'nervous', 'pelvic', 'floor', 'autonomic',
                    'inflammation', 'migraine', 'fatigue', 'anxiety', 'depression', 'stress',
                    'therapy', 'treatment', 'surgery', 'recovery', 'memory', 'learning', 'mind',
                    'health', 'symptom', 'dysfunction', 'illness', 'disease', 'body', 'brain',
                    'relationship', 'career', 'education', 'friendship', 'love', 'marriage',
                    'divorce', 'parenting', 'children', 'housing', 'transportation', 'food',
                    'clothing', 'leisure', 'vacation', 'hobby', 'passion', 'purpose', 'meaning',
                    'fulfillment', 'happiness', 'joy', 'sadness', 'anger', 'fear', 'identity',
                    'status', 'prestige', 'recognition', 'fame', 'legacy', 'death', 'grief', 'loss',
                    'growth', 'transition', 'change', 'evolution', 'development', 'maturity',
                    'responsibility', 'independence', 'interdependence', 'contract', 'money',
                    'family', 'politics', 'study', 'loneliness', 'stake', 'debate', 'regime',
                    'protocol', 'birth', 'rate', 'salary', 'rent', 'lease', 'interview', 'coworker',
                    'manager', 'meeting', 'deadline', 'budget', 'loan', 'work', 'power bi'
                }

                len_name = len(tok_lower)
                # Skip single-word entities that are short, unless explicitly allowlisted
                if ' ' not in tok_lower:  # single word
                    if len_name <= 3 and tok_lower not in SHORT_ALLOWLIST:
                        continue
                    if len_name == 4 and tok_lower not in SHORT_ALLOWLIST:
                        # For 4-letter words, require PROPN kind (we'll check later via kind assignment)
                        # But we can't know kind yet. We'll skip unless it looks like a proper noun (capitalized)
                        # For now, skip all 4-letter non-allowlisted single words
                        continue
                # For multi-word phrases, keep them (more likely to be meaningful)

                # Determine kind based on hints or keyword categories
                kind = None
                # Check explicit hints first
                for hint, inferred_kind in ENTITY_KIND_HINTS.items():
                    if hint in tok_lower:
                        kind = inferred_kind
                        break
                if kind is None:
                    # Check keyword categories
                    if tok_lower in TECH_TOKENS:
                        kind = 'tech'
                    elif tok_lower in HEALTH_TOKENS:
                        kind = 'health'
                    elif tok_lower in LIFE_TOKENS:
                        kind = 'life'
                    else:
                        # Default classification
                        if any(tok_lower in kw for kw in ['system', 'theory', 'law', 'principle', 'model', 'framework', 'invariant', 'structure', 'dynamics', 'selection', 'adaptation', 'coordination', 'memory']):
                            kind = 'concept'
                        elif any(tok_lower in kw for kw in ['project', 'build', 'create', 'design', 'implement']):
                            kind = 'project'
                        else:
                            kind = 'concept'  #保守的默认
                key = f"{normalize_entity_name(tok)}::{kind}"
                if key not in entity_key_to_id:
                    entity_id = f"ent_{entity_counter}"
                    entity_key_to_id[key] = entity_id
                    entities_dict[entity_id] = {
                        'entity_id': entity_id,
                        'name': tok,
                        'normalized': normalize_entity_name(tok),
                        'kind': kind,
                        'key': key
                    }
                    entity_counter += 1
                # Track which windows this entity appears in (for frequency filtering)
                entity_window_counts[entity_key_to_id[key]] += 1

    print(f"  Entities before filtering: {len(entities_dict)}")
    # Filter entities: must appear in at least 2 windows AND not in >30% of all windows (generic filter)
    total_windows_count = len(windows_dict)  # Number of windows extracted
    max_window_fraction = 0.3  # entity appearing in >30% of windows is likely generic
    entities_dict = {eid: ent for eid, ent in entities_dict.items()
                     if entity_window_counts[eid] >= 2 and
                     entity_window_counts[eid] <= max_window_fraction * total_windows_count}
    print(f"  Entities after window≥2 and freq≤30% filter: {len(entities_dict)}")

    # Entities will be written after importance scoring (later)

    # === EVENTS & CLAIMS extraction from snippets ===
    print("Extracting events and claims...")
    events_dict = {}
    claims_dict = {}
    event_counter = 0
    claim_counter = 0

    EVENT_PATTERNS = [
        (r'\b(discovered|found|realized|noticed|observed|saw|learned|understood|recognized)\b', 'realization'),
        (r'\b(created|made|built|constructed|designed|implemented|coded|wrote|developed|engineered)\b', 'creation'),
        (r'\b(failed|crashed|broke|error|bug|issue|problem|wrote|crashed|collapsed)\b', 'failure'),
        (r'\b(fixed|solved|resolved|debugged|patched|repaired|corrected)\b', 'resolution'),
        (r'\b(test|experiment|trial|tested|experimented|trialled|pilot)\b', 'test'),
        (r'\b(meeting|call|conversation|discussion|talk|chat|interview)\b', 'interaction'),
        (r'\b(decided|choice|chose|selection|picked|determined)\b', 'decision'),
        (r'\b(changed|shifted|transitioned|evolved|transformed|converted)\b', 'change'),
        (r'\b(question|asked|wondered|curious|inquired|query)\b', 'inquiry'),
        (r'\b(explained|described|defined|clarified|elaborated|outlined)\b', 'explanation'),
        (r'\b(started|began|commenced|initiated|launched|kicked off)\b', 'initiation'),
        (r'\b(finished|completed|concluded|ended|wrapped up)\b', 'completion'),
        (r'\b(updated|modified|adjusted|refined|improved|enhanced)\b', 'modification')
    ]

    def extract_events_from_text(text, window_id):
        nonlocal event_counter
        events = []
        sentences = re.split(r'[.!?]+', text)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            for pattern, etype in EVENT_PATTERNS:
                if re.search(pattern, sent, re.IGNORECASE):
                    event_id = f"ev_{event_counter}"
                    event_counter += 1
                    # Simple timestamp extraction from window
                    ts = windows_dict[window_id]['timestamp'] if window_id in windows_dict else None
                    date_str = windows_dict[window_id]['date'] if window_id in windows_dict else 'unknown'
                    events.append({
                        'event_id': event_id,
                        'type': etype,
                        'text': sent[:200],
                        'window_id': window_id,
                        'timestamp': ts,
                        'date': date_str,
                        'confidence': 0.7  # heuristic
                    })
                    break  # one event type per sentence
        return events

    def extract_claims_from_text(text, window_id):
        nonlocal claim_counter
        claims = []
        sentences = re.split(r'[.!?]+', text)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            # Look for claim patterns: "X is Y", "X does Y", "X means Y", "X implies Y"
            if re.search(r'\b(is|are|does|do|means|implies|suggests|shows|proves|demonstrates|believes|thinks|considers)\b', sent, re.IGNORECASE):
                # Determine polarity with gradient including neutral
                polarity = 0.0
                # Strong negation -> negative
                if re.search(r'\b(not|no|never|none|cannot|can\'t|won\'t|don\'t|doesn\'t|didn\'t|isn\'t|aren\'t|wasn\'t|weren\'t|fake|wrong|false|incorrect|bad|fail|impossible)\b', sent, re.IGNORECASE):
                    polarity = -0.5
                # Hedging/modal -> neutral
                elif re.search(r'\b(might|may|could|would|should|possibly|perhaps|maybe|probably|likely|seems|appears|suggests)\b', sent, re.IGNORECASE):
                    polarity = 0.0
                # Affirmative -> positive
                else:
                    polarity = 0.5
                claim_id = f"cl_{claim_counter}"
                claim_counter += 1
                claims.append({
                    'claim_id': claim_id,
                    'text': sent[:200],
                    'window_id': window_id,
                    'polarity': polarity,
                    'confidence': 0.6,
                    'half_life': '30d'  # default
                })
        return claims

    # Extract from top snippets of promoted clusters
    for cid, (fp, title_tuple, score) in promoted.items():
        idxs = final_clusters[cid][:5]
        for i in idxs:
            chunk = chunks[i]
            win_id = f"win_{i}"
            events = extract_events_from_text(chunk['text'], win_id)
            for ev in events:
                events_dict[ev['event_id']] = ev
            claims = extract_claims_from_text(chunk['text'], win_id)
            for cl in claims:
                claims_dict[cl['claim_id']] = cl

    print(f"  Events: {len(events_dict)}")
    print(f"  Claims: {len(claims_dict)}")

    # === RELATION EXTRACTION ===
    print("Extracting relations...")
    relations_list = []

    # 1) Co-occurrence based: entities appearing together in windows
    print("  - co-occurrence relations")
    cooccurrence = Counter()
    win_entities = defaultdict(set)
    for win_id, win in windows_dict.items():
        text = win['text'].lower()
        for ent_id, ent in entities_dict.items():
            if ent['name'].lower() in text:
                win_entities[win_id].add(ent_id)

    # Count co-occurrences
    for win_id, ent_set in win_entities.items():
        ent_list = list(ent_set)
        for i in range(len(ent_list)):
            for j in range(i+1, len(ent_list)):
                pair = tuple(sorted([ent_list[i], ent_list[j]]))
                cooccurrence[pair] += 1

    # Create related_to edges for pairs with ≥5 co-occurrences
    for (src, tgt), count in cooccurrence.items():
        if count >= 5:
            relations_list.append({
                'source': src,
                'target': tgt,
                'type': 'related_to',
                'weight': min(count / 50.0, 1.0),  # normalize, cap at 1.0
                'evidence_count': count
            })

    print(f"  Co-occurrence relations: {len([r for r in relations_list if r['type']=='related_to'])}")

    # 2) Event-mediated relations
    print("  - event-mediated relations")
    # Simple mapping: event type → relation type heuristic
    for ev_id, event in events_dict.items():
        ev_type = event['type']
        win_id = event['window_id']
        # Find entities in this window
        ent_ids = win_entities.get(win_id, set())
        if len(ent_ids) < 2:
            continue
        # For each pair of entities in this window, infer relation from event type
        ent_list = list(ent_ids)
        for i in range(len(ent_list)):
            for j in range(len(ent_list)):
                if i == j:
                    continue
                src = ent_list[i]
                tgt = ent_list[j]
                # Determine relation type based on event type and entity kinds (simple heuristic)
                rel_type = 'related_to'
                src_kind = entities_dict[src]['kind']
                tgt_kind = entities_dict[tgt]['kind']
                if ev_type == 'realization':
                    if src_kind in ('concept', 'belief'):
                        rel_type = 'believes'
                    else:
                        rel_type = 'realizes'
                elif ev_type == 'creation':
                    if tgt_kind in ('tech', 'tool'):
                        rel_type = 'creates'
                    else:
                        rel_type = 'produces'
                elif ev_type == 'failure':
                    rel_type = 'struggles_with'
                elif ev_type == 'change':
                    rel_type = 'affects'
                elif ev_type == 'decision':
                    rel_type = 'chooses'
                elif ev_type == 'inquiry':
                    rel_type = 'questions'
                # Add relation
                relations_list.append({
                    'source': src,
                    'target': tgt,
                    'type': rel_type,
                    'weight': 0.7,
                    'evidence_event': ev_id
                })

    print(f"  Total relations after event mediation: {len(relations_list)}")

    # Relation sparsification: prune low-weight edges if enabled
    if config.get('relation_sparsification', False):
        threshold = config.get('relation_min_weight', 0.05)
        before = len(relations_list)
        relations_list = [r for r in relations_list if r.get('weight', 0) >= threshold]
        after = len(relations_list)
        print(f"  Relation sparsification (threshold={threshold}): removed {before-after} relations, {after} remain")

    # Write relations.json
    relations_path = os.path.join(hybrid_dir, 'relations.json')
    with open(relations_path, 'w') as f:
        json.dump(relations_list, f, indent=2)
    print(f"  Relations written: {len(relations_list)}")

    # Write events.json
    with open(os.path.join(graph_dir, 'events.json'), 'w') as f:
        json.dump(events_dict, f, indent=2)

    # Event pattern mining: find frequent co-occurring event type pairs
    if config.get('event_pattern_mining', False):
        min_support = config.get('event_pattern_min_support', 3)
        win_event_types = defaultdict(set)
        for ev in events_dict.values():
            win_id = ev['window_id']
            win_event_types[win_id].add(ev['type'])
        pair_counts = Counter()
        for types_set in win_event_types.values():
            types_list = list(types_set)
            for i in range(len(types_list)):
                for j in range(i+1, len(types_list)):
                    pair = tuple(sorted([types_list[i], types_list[j]]))
                    pair_counts[pair] += 1
        patterns = [{"types": list(pair), "support": count} for pair, count in pair_counts.items() if count >= min_support]
        patterns_path = os.path.join(graph_dir, 'patterns.json')
        with open(patterns_path, 'w') as f:
            json.dump(patterns, f, indent=2)
        print(f"  Event patterns: {len(patterns)} patterns with support>={min_support}")

    # Write claims.json
    with open(os.path.join(graph_dir, 'claims.json'), 'w') as f:
        json.dump(claims_dict, f, indent=2)

    # === EDGES: Build relationships ===
    print("Building edges...")
    edges_list = []

    # Edge type 1: Window -> Entity (mentions)
    print("  - window→entity mentions")
    for window_id, window in windows_dict.items():
        text = window['text'].lower()
        for ent_id, entity in entities_dict.items():
            ent_name = entity['name'].lower()
            if ent_name in text:
                edges_list.append({
                    'source': window_id,
                    'target': ent_id,
                    'type': 'mentions',
                    'weight': 1.0
                })

    # Edge type 2: Event -> Entity (participates)
    print("  - event→entity participation")
    for ev_id, event in events_dict.items():
        win_id = event['window_id']
        win_text = windows_dict[win_id]['text'].lower()
        for ent_id, entity in entities_dict.items():
            ent_name = entity['name'].lower()
            if ent_name in win_text:
                edges_list.append({
                    'source': ev_id,
                    'target': ent_id,
                    'type': 'participates',
                    'weight': 0.8
                })

    # Edge type 3: Event -> Event (followed_by within 7d on same page)
    print("  - event→event followed_by")
    # Group events by cluster/page (approximate via window similarity)
    events_by_cid = defaultdict(list)
    for ev_id, event in events_dict.items():
        win_id = event['window_id']
        # Find which cluster this window belongs to
        found_cid = None
        for cid, idxs in final_clusters.items():
            if int(win_id.replace('win_', '')) in idxs:
                found_cid = cid
                break
        if found_cid:
            events_by_cid[found_cid].append(ev_id)

    for cid, ev_list in events_by_cid.items():
        # Sort by timestamp
        sorted_ev = sorted(ev_list, key=lambda e: events_dict[e]['timestamp'] or 0)
        for i in range(len(sorted_ev)-1):
            ev1, ev2 = sorted_ev[i], sorted_ev[i+1]
            ts1 = events_dict[ev1]['timestamp']
            ts2 = events_dict[ev2]['timestamp']
            if ts1 and ts2 and (ts2 - ts1) <= 7*24*3600:
                edges_list.append({
                    'source': ev1,
                    'target': ev2,
                    'type': 'followed_by',
                    'weight': 0.6
                })

    # Edge type 4: Page -> Entity (via canonical page entity)
    print("  - page→entity links")
    for topic_uuid, topic_data in registry.items():
        slug = topic_data['slug']
        cid = topic_data['cluster_id']
        page_entity_id = f"page_{slug}"
        # Create page entities
        if page_entity_id not in entities_dict:
            entities_dict[page_entity_id] = {
                'entity_id': page_entity_id,
                'name': topic_data['title'],
                'normalized': normalize_entity_name(topic_data['title']),
                'kind': 'page',
                'key': f"{normalize_entity_name(topic_data['title'])}::page"
            }
        # Link page to entities mentioned in its snippets
        idxs = final_clusters[cid][:10]
        for i in idxs:
            win_id = f"win_{i}"
            for ent_id, entity in entities_dict.items():
                if entity['kind'] == 'page':
                    continue
                ent_name = entity['name'].lower()
                win_text = chunks[i]['text'].lower()
                if ent_name in win_text:
                    edges_list.append({
                        'source': page_entity_id,
                        'target': ent_id,
                        'type': 'mentions',
                        'weight': 0.9
                    })

    print(f"  Total edges: {len(edges_list)}")
    # Write edges.json
    with open(os.path.join(graph_dir, 'edges.json'), 'w') as f:
        json.dump(edges_list, f, indent=2)

    # === REVIEW FILES ===
    print("Generating review files...")

    # Claim conflicts: opposite polarity claims with ≥2 shared entities AND temporal proximity (≤30d)
    print("  - claim conflicts")
    claim_conflicts = []
    claim_items = list(claims_dict.items())
    for i in range(len(claim_items)):
        for j in range(i+1, len(claim_items)):
            cid1, cl1 = claim_items[i]
            cid2, cl2 = claim_items[j]
            if cl1['polarity'] * cl2['polarity'] < 0:  # opposite polarity
                # Check temporal proximity first (cheap filter)
                win1 = cl1['window_id']
                win2 = cl2['window_id']
                ts1 = windows_dict[win1]['timestamp']
                ts2 = windows_dict[win2]['timestamp']
                if ts1 and ts2:
                    days_diff = abs(ts2 - ts1) / (24*3600)
                    if days_diff > 30:
                        continue  # too far apart
                # Check entity overlap
                text1 = windows_dict[win1]['text'].lower()
                text2 = windows_dict[win2]['text'].lower()
                # Count shared entities
                overlap = 0
                for ent_id, entity in entities_dict.items():
                    ent_name = entity['name'].lower()
                    if ent_name in text1 and ent_name in text2:
                        overlap += 1
                        if overlap >= 2:
                            break
                if overlap >= 2:  # at least 2 shared entities
                    claim_conflicts.append({
                        'claim1': cid1,
                        'claim2': cid2,
                        'text1': cl1['text'],
                        'text2': cl2['text'],
                        'overlap_entities': overlap,
                        'window1': win1,
                        'window2': win2
                    })

    with open(os.path.join(hybrid_dir, '_review_claim_conflicts.md'), 'w') as f:
        f.write(f"# Claim Conflicts Review\n\n")
        f.write(f"Total conflicting claim pairs: {len(claim_conflicts)}\n\n")
        for idx, cc in enumerate(claim_conflicts[:50]):  # limit to 50
            f.write(f"## Conflict {idx+1}\n\n")
            f.write(f"- **Claim 1:** {cc['claim1']}\n")
            f.write(f"  - {cc['text1']}\n")
            f.write(f"- **Claim 2:** {cc['claim2']}\n")
            f.write(f"  - {cc['text2']}\n")
            f.write(f"- **Shared entities:** {cc['overlap_entities']}\n")
            f.write(f"- **Windows:** {cc['window1']}, {cc['window2']}\n\n")
        if len(claim_conflicts) > 50:
            f.write(f"... and {len(claim_conflicts)-50} more.\n")

    # High-importance events
    print("  - high-importance events")
    event_scores = []
    for ev_id, event in events_dict.items():
        # Importance = confidence * (1 + number of participating entities)
        entity_participants = sum(1 for e in edges_list if e['source'] == ev_id and e['type'] == 'participates')
        score = event['confidence'] * (1 + entity_participants * 0.5)
        event_scores.append((ev_id, score, event))

    event_scores.sort(key=lambda x: -x[1])
    top_events = event_scores[:30]

    with open(os.path.join(hybrid_dir, '_review_events_high.md'), 'w') as f:
        f.write(f"# High-Importance Events\n\n")
        f.write(f"Total events: {len(events_dict)}\n\n")
        f.write(f"## Top 30 by Importance\n\n")
        for ev_id, score, event in top_events:
            f.write(f"### {ev_id}\n\n")
            f.write(f"- **Type:** {event['type']}\n")
            f.write(f"- **Text:** {event['text']}\n")
            f.write(f"- **Date:** {event['date']}\n")
            f.write(f"- **Importance score:** {score:.3f}\n")
            linked_entities = [e['target'] for e in edges_list if e['source'] == ev_id and e['type'] == 'participates']
            f.write(f"- **Entities:** {', '.join(linked_entities[:5])}\n\n")

    # === IMPORTANCE SCORING ===
    print("\nComputing entity importance scores...")
    # Build win_entities mapping (entity -> set of windows)
    win_entities = defaultdict(set)
    for win_id, win in windows_dict.items():
        text = win['text'].lower()
        for ent_id, ent in entities_dict.items():
            if ent['name'].lower() in text:
                win_entities[win_id].add(ent_id)

    # Build window -> month mapping
    win_month = {}
    for win_id, win in windows_dict.items():
        date_str = win['date']
        if date_str and date_str != 'unknown':
            win_month[win_id] = date_str[:7]  # YYYY-MM
        else:
            win_month[win_id] = None

    # Count relation degree per entity
    rel_degree = Counter()
    for r in relations_list:
        rel_degree[r['source']] += 1
        rel_degree[r['target']] += 1

    # Compute temporal span (distinct months) per entity
    entity_months = defaultdict(set)
    for win_id, ent_set in win_entities.items():
        month = win_month.get(win_id)
        if month:
            for ent_id in ent_set:
                entity_months[ent_id].add(month)

    # Compute importance scores
    import math
    scores = []
    for eid, ent in entities_dict.items():
        freq = entity_window_counts.get(eid, 0)
        freq_score = math.log(1 + freq)
        tspan = len(entity_months.get(eid, set()))
        rdeg = rel_degree.get(eid, 0)
        rel_score = math.log(1 + rdeg)
        importance = freq_score + 1.0 * tspan + 0.5 * rel_score
        ent['importance_score'] = round(importance, 4)
        scores.append(importance)

    print(f"  Importance scores computed (mean: {sum(scores)/len(scores):.3f}, median: {sorted(scores)[len(scores)//2]:.3f})")

    # Apply entity blacklist overrides: remove any entity whose name matches a blacklisted phrase
    before_count = len(entities_dict)
    entities_dict = {eid: ent for eid, ent in entities_dict.items()
                     if ent['name'].lower().strip() not in TIER_B_PHRASES
                     and ent.get('normalized', '').lower().strip() not in TIER_B_PHRASES}
    after_count = len(entities_dict)
    print(f"  Blacklist applied: removed {before_count - after_count} entities (from {before_count} to {after_count})")

    # Apply importance filter if configured
    imp_threshold = config.get('importance_min_score')
    if imp_threshold is not None:
        before_imp = len(entities_dict)
        entities_dict = {eid: ent for eid, ent in entities_dict.items()
                         if ent.get('importance_score', 0) >= imp_threshold}
        after_imp = len(entities_dict)
        print(f"  Importance filter applied (threshold={imp_threshold}): removed {before_imp - after_imp} entities (from {before_imp} to {after_imp})")
        # Write importance metrics for researcher validation
        imp_metrics_path = os.path.join(graph_dir, 'importance_metrics.json')
        with open(imp_metrics_path, 'w') as f:
            json.dump({"removed_count": before_imp - after_imp}, f)

    # Centrality filtering: remove entities with low window count (degree)
    if config.get('centrality_filtering', False):
        degree_thr = config.get('centrality_min_degree', 3)
        before_deg = len(entities_dict)
        entities_dict = {eid: ent for eid, ent in entities_dict.items()
                         if len(ent.get('windows', [])) >= degree_thr}
        after_deg = len(entities_dict)
        print(f"  Centrality filter (degree>={degree_thr}): removed {before_deg-after_deg} entities, {after_deg} remain")

    # Write entities.json with importance to graph_dir
    with open(os.path.join(graph_dir, 'entities.json'), 'w') as f:
        json.dump(entities_dict, f, indent=2)

    # === OBSERVABILITY: Export top entities and statistics ===
    print("\n=== GENERATING OBSERVABILITY REPORTS ===")

    # Prepare sorted entities by importance
    sorted_entities = sorted(entities_dict.items(), key=lambda x: x[1].get('importance_score', 0), reverse=True)

    # 1) Top 200 entities CSV
    top200_csv = os.path.join(hybrid_dir, 'top200_entities.csv')
    with open(top200_csv, 'w') as f:
        f.write('rank,name,kind,importance_score,mentions\n')
        for rank, (eid, ent) in enumerate(sorted_entities[:200], 1):
            freq = entity_window_counts.get(eid, 0)
            f.write(f"{rank},{ent['name']},{ent['kind']},{ent.get('importance_score', 0):.4f},{freq}\n")
    print(f"  Top 200 entities written to: {top200_csv}")

    # 2) Health/Life counts
    health_count = sum(1 for e in entities_dict.values() if e['kind'] == 'health')
    life_count = sum(1 for e in entities_dict.values() if e['kind'] == 'life')
    concept_count = sum(1 for e in entities_dict.values() if e['kind'] == 'concept')
    total = len(entities_dict)
    print(f"\n  Entity kind distribution (full corpus):")
    print(f"    Total: {total}")
    print(f"    Concept: {concept_count} ({concept_count/total*100:.1f}%)")
    print(f"    Health: {health_count} ({health_count/total*100:.1f}%)")
    print(f"    Life: {life_count} ({life_count/total*100:.1f}%)")
    print(f"    Tech: {sum(1 for e in entities_dict.values() if e['kind']=='tech')} ({sum(1 for e in entities_dict.values() if e['kind']=='tech')/total*100:.1f}%)")

    # 3) Importance score distribution
    import_scores = [e.get('importance_score', 0) for e in entities_dict.values()]
    print(f"\n  Importance score distribution:")
    print(f"    Mean: {sum(import_scores)/len(import_scores):.3f}")
    print(f"    Median: {sorted(import_scores)[len(import_scores)//2]:.3f}")
    print(f"    Min: {min(import_scores):.3f}")
    print(f"    Max: {max(import_scores):.3f}")
    print(f"    P90: {sorted(import_scores)[int(len(import_scores)*0.9)]:.3f}")
    print(f"    P95: {sorted(import_scores)[int(len(import_scores)*0.95)]:.3f}")

    # 4) Top relations by frequency
    rel_type_counts = Counter(r['type'] for r in relations_list)
    rel_csv = os.path.join(hybrid_dir, 'relation_distribution.csv')
    with open(rel_csv, 'w') as f:
        f.write('relation_type,count,percentage\n')
        total_rels = len(relations_list)
        for rtype, count in rel_type_counts.most_common():
            f.write(f"{rtype},{count},{count/total_rels*100:.2f}%\n")
    print(f"\n  Relation distribution written to: {rel_csv}")
    print(f"  Total relations: {len(relations_list):,}")

    # 5) Sample top 50 entities for quick review
    top50_txt = os.path.join(hybrid_dir, 'top50_entities.txt')
    with open(top50_txt, 'w') as f:
        f.write("=== TOP 50 ENTITIES BY IMPORTANCE ===\n\n")
        for rank, (eid, ent) in enumerate(sorted_entities[:50], 1):
            f.write(f"{rank:2d}. {ent.get('importance_score', 0):6.2f}  {ent['name'][:30]:30s}  {ent['kind']}\n")
    print(f"  Top 50 entities written to: {top50_txt}")

    # === DIAGNOSTIC 2: Entity Shape Stats (Top 500) ===
    print("\n  Generating entity shape stats...")
    shape_stats = []
    for rank, (eid, ent) in enumerate(sorted_entities[:500], 1):
        name = ent['name']
        length = len(name)
        word_count = len(name.split())
        has_digit = any(c.isdigit() for c in name)
        has_upper = any(c.isupper() for c in name)
        is_alpha_only = name.isalpha()
        contains_non_ascii = not all(ord(c) < 128 for c in name)
        contains_punct = any(not c.isalnum() and not c.isspace() for c in name)
        head_pos = 'UNKNOWN'
        try:
            if HAS_SPACY:
                doc = NLP(name)
                if doc and len(doc) > 0:
                    head = doc[0] if len(doc) == 1 else doc[-1]
                    if head:
                        head_pos = head.pos_
        except:
            pass
        win_ids = []
        for win_id, ents in win_entities.items():
            if eid in ents:
                win_ids.append(win_id)
                if len(win_ids) >= 3:
                    break
        shape_stats.append({
            'rank': rank,
            'entity': name,
            'length': length,
            'word_count': word_count,
            'has_digit': has_digit,
            'has_upper': has_upper,
            'is_alpha_only': is_alpha_only,
            'contains_non_ascii': contains_non_ascii,
            'contains_punct': contains_punct,
            'head_pos': head_pos,
            'freq': entity_window_counts.get(eid, 0),
            'score': ent.get('importance_score', 0),
            'example_windows': ','.join(win_ids[:3])
        })
    shape_path = os.path.join(hybrid_dir, 'entity_shape_stats.csv')
    with open(shape_path, 'w') as f:
        f.write('rank,entity,length,word_count,has_digit,has_upper,is_alpha_only,contains_non_ascii,contains_punct,head_pos,freq,score,example_windows\n')
        for s in shape_stats:
            f.write(f"{s['rank']},{s['entity']},{s['length']},{s['word_count']},{s['has_digit']},{s['has_upper']},{s['is_alpha_only']},{s['contains_non_ascii']},{s['contains_punct']},{s['head_pos']},{s['freq']},{s['score']:.4f},{s['example_windows']}\n")
    print(f"  ✓ entity_shape_stats.csv")

    # === DIAGNOSTIC 3: Entity Cluster Coverage (Top 500) ===
    print("\n  Generating cluster coverage stats...")
    entity_clusters = defaultdict(set)
    for cid, idxs in final_clusters.items():
        for idx in idxs:
            win_id = f"win_{idx}"
            for ent_id in win_entities.get(win_id, []):
                entity_clusters[ent_id].add(cid)
    promoted_clusters = set(final_clusters.keys())
    cluster_cov_path = os.path.join(hybrid_dir, 'entity_cluster_coverage.csv')
    with open(cluster_cov_path, 'w') as f:
        f.write('rank,entity,total_clusters,unique_clusters,promoted_clusters,promoted_fraction,top_clusters\n')
        for rank, (eid, ent) in enumerate(sorted_entities[:500], 1):
            clusters = entity_clusters.get(eid, set())
            total = len(clusters)
            promoted_count = len(clusters & promoted_clusters)
            promoted_frac = promoted_count / total if total > 0 else 0
            top_clusters = ','.join(str(c) for c in list(clusters)[:5])
            f.write(f"{rank},{ent['name']},{total},{total},{promoted_count},{promoted_frac:.3f},{top_clusters}\n")
    print(f"  ✓ entity_cluster_coverage.csv")

    # === DIAGNOSTIC 4: Anchor Search ===
    print("\n  Searching for anchor entities...")
    anchors = ['openclaw', 'chronic pain', 'pain', 'job', 'boss', 'relationship', 'power bi', 'sql server']
    normalized_lookup = {}
    for eid, ent in entities_dict.items():
        norm1 = ent.get('normalized', '')
        norm2 = ent['name'].lower().replace(' ', '')
        normalized_lookup[norm1] = (eid, ent)
        normalized_lookup[norm2] = (eid, ent)
    anchor_path = os.path.join(hybrid_dir, 'anchors_presence.csv')
    with open(anchor_path, 'w') as f:
        f.write('anchor,entity_id,found,freq,importance_score,importance_rank,tspan_months,rel_degree,example_windows\n')
        for anchor in anchors:
            anchor_norm = anchor.lower()
            found = False
            eid, ent = None, None
            # Try exact normalized match first
            if anchor_norm in normalized_lookup:
                eid, ent = normalized_lookup[anchor_norm]
                found = True
            else:
                # Try word-boundary regex match against entity names
                pattern = r'\b' + re.escape(anchor_norm) + r'\b'
                for candidate_ent in entities_dict.values():
                    name_lower = candidate_ent['name'].lower()
                    if re.search(pattern, name_lower):
                        eid, ent = next(((e, ent) for e, ent in entities_dict.items() if ent['name'] == candidate_ent['name']), (None, None))
                        if eid:
                            found = True
                            break
            if found and ent:
                freq = entity_window_counts.get(eid, 0)
                score = ent.get('importance_score', 0)
                rank = next((i+1 for i, (eid2, ent2) in enumerate(sorted_entities) if eid2 == eid), 0)
                tspan = len(entity_months.get(eid, set()))
                rdeg = rel_degree.get(eid, 0)
                win_ids = [win_id for win_id, ents in win_entities.items() if eid in ents][:3]
                f.write(f"{anchor},{ent['name']},YES,{freq},{score:.4f},{rank},{tspan},{rdeg},{','.join(win_ids)}\n")
            else:
                f.write(f"{anchor},,NO,0,0.0000,0,0,0,\n")
    print(f"  ✓ anchors_presence.csv")

    print("\n=== DIAGNOSTIC REPORTS GENERATED ===")
    print("These will help interpret the 150k results.")

    # Combine all graph files into hybrid directory
    import shutil
    for fn in ['entities.json', 'events.json', 'claims.json', 'windows.jsonl', 'edges.json']:
        src = os.path.join(graph_dir, fn)
        dst = os.path.join(hybrid_dir, fn)
        shutil.copy2(src, dst)

    print(f"\nHybrid bundle complete: {hybrid_dir}")
    print(f"  - Core pages: {len(core_entries)}")
    print(f"  - Projects: {len(project_entries)}")
    print(f"  - Concepts: {len(concept_entries)}")
    print(f"  - Graph: entities={len(entities_dict)}, events={len(events_dict)}, claims={len(claims_dict)}, windows={len(windows_list)}, edges={len(edges_list)}")
    print(f"  - Review files: claim conflicts, high-importance events")

    # === IMPORTANCE SCORING ===
    print("\nComputing entity importance scores...")
    # Build win_entities mapping (entity -> set of windows)
    win_entities = defaultdict(set)
    for win_id, win in windows_dict.items():
        text = win['text'].lower()
        for ent_id, ent in entities_dict.items():
            if ent['name'].lower() in text:
                win_entities[win_id].add(ent_id)

    # Build window -> month mapping
    win_month = {}
    for win_id, win in windows_dict.items():
        date_str = win['date']
        if date_str and date_str != 'unknown':
            win_month[win_id] = date_str[:7]  # YYYY-MM
        else:
            win_month[win_id] = None

    # Count relation degree per entity
    rel_degree = Counter()
    for r in relations_list:
        rel_degree[r['source']] += 1
        rel_degree[r['target']] += 1

    # Compute temporal span (distinct months) per entity
    entity_months = defaultdict(set)
    for win_id, ent_set in win_entities.items():
        month = win_month.get(win_id)
        if month:
            for ent_id in ent_set:
                entity_months[ent_id].add(month)

    # Compute importance scores
    import math
    scores = []
    for eid, ent in entities_dict.items():
        freq = entity_window_counts.get(eid, 0)
        freq_score = math.log(1 + freq)
        tspan = len(entity_months.get(eid, set()))
        rdeg = rel_degree.get(eid, 0)
        rel_score = math.log(1 + rdeg)
        importance = freq_score + 1.0 * tspan + 0.5 * rel_score
        ent['importance_score'] = round(importance, 4)
        scores.append(importance)

    print(f"  Importance scores computed (mean: {sum(scores)/len(scores):.3f}, median: {sorted(scores)[len(scores)//2]:.3f})")

    # Write entities.json with importance (to both locations)
    for out_dir in [graph_dir, hybrid_dir]:
        with open(os.path.join(out_dir, 'entities.json'), 'w') as f:
            json.dump(entities_dict, f, indent=2)
    print(f"  Entities.json written with importance scores")

    # Final summary
    print(f"\n=== Alexandria v0 Complete ===")
    print(f"Total topics: {len(registry)}")
    print(f"Graph edges: {len(edges_list)}")
    print(f"Output: {hybrid_dir}")

def perform_retitling(promoted, final_clusters, final_fps, chunks, embs, wiki_dir=None):
    import re
    from collections import defaultdict
    if wiki_dir is None:
        wiki_dir = Path('library/wiki/topics')
    else:
        wiki_dir = Path(wiki_dir)
    # Aggressive cleaning patterns
    URL_RE = re.compile(r'https?://\S+|www\.\S+')
    PATH_RE = re.compile(r'(?:\b[cC]:[\\/]|/home/|\.py\b|\.sql\b|\.md\b|\.json\b)')
    FENCE_RE = re.compile(r'```.*?```', re.DOTALL)
    UI_CLEAN_RE = re.compile(r'\b(?:click|button|field|input|link|image|server|row|column|grid|step)\b', re.IGNORECASE)
    def clean_text(text):
        text = FENCE_RE.sub('', text)
        text = URL_RE.sub('', text)
        text = PATH_RE.sub('', text)
        text = UI_CLEAN_RE.sub('', text)
        text = text.lower()
        text = re.sub(r'[^\w\s-]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    def generate_ngrams(tokens):
        ngrams = []
        n = len(tokens)
        for size in (2,3,4):
            for i in range(n - size + 1):
                gram = tokens[i:i+size]
                if len(' '.join(gram)) < 6 or len(' '.join(gram)) > 42:
                    continue
                if any(tok in STOPWORDS or len(tok) <= 2 for tok in gram):
                    continue
                if not any(tok in NOUNS for tok in gram):
                    continue
                ngrams.append(' '.join(gram))
        return ngrams
    promoted_cids = list(promoted.keys())
    C_total = len(promoted_cids)
    # Precompute window data and candidate phrase sets for all promoted clusters
    cluster_window_data = {}
    cluster_phrase_sets = {}
    for cid in promoted_cids:
        idxs = final_clusters[cid]
        win_data = []
        for idx in idxs:
            raw = chunks[idx]['text']
            clean = clean_text(raw)
            tokens = re.findall(r'\b\w[\w-]*\w\b', clean)
            if len(tokens) < 2:
                continue
            win_data.append({
                'idx': idx,
                'tokens': tokens,
                'emb': embs[idx]
            })
        cluster_window_data[cid] = win_data
        # phrase to set of window indices
        phrase_docs = defaultdict(set)
        for wd in win_data:
            phs = generate_ngrams(wd['tokens'])
            for ph in phs:
                phrase_docs[ph].add(wd['idx'])
        # keep phrases appearing in >=2 windows
        cand_set = {ph for ph, wins in phrase_docs.items() if len(wins) >= 2}
        cluster_phrase_sets[cid] = cand_set
    # Global IDF counts
    global_df = Counter()
    for cid in promoted_cids:
        for ph in cluster_phrase_sets[cid]:
            global_df[ph] += 1
    global_idf = {ph: np.log((C_total+1)/(df+1)) for ph, df in global_df.items()}
    # Compute full candidate scores for clusters; store dict of candidates
    cluster_candidates = {}
    for cid in promoted_cids:
        win_data = cluster_window_data[cid]
        centroid = final_fps[cid]['centroid']
        # Build phrase->list of window indices again
        phrase_win_sets = defaultdict(set)
        for wd in win_data:
            phs = generate_ngrams(wd['tokens'])
            for ph in phs:
                phrase_win_sets[ph].add(wd['idx'])
        cand = {}
        for ph, win_set in phrase_win_sets.items():
            if len(win_set) < 2:
                continue
            df_c = len(win_set)
            # centrality
            sims = []
            for wi in win_set:
                w_emb = embs[wi]
                v1 = w_emb; v2 = centroid
                cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
                sims.append(cos)
            centrality = float(np.mean(sims)) if sims else 0.0
            idf = global_idf.get(ph, 0.0)
            score = centrality * np.log1p(df_c) * idf
            cand[ph] = {
                'score': score,
                'centrality': centrality,
                'df_c': df_c,
                'idf': idf,
                'windows': list(win_set)
            }
        cluster_candidates[cid] = cand
    # Build new_survivors by selecting best candidate per cluster, then dedup by new title
    new_survivors = {}
    for cid in promoted_cids:
        cand = cluster_candidates.get(cid, {})
        if not cand:
            continue
        sorted_phrases = sorted(cand.items(), key=lambda x: -x[1]['score'])
        primary = None
        primary_data = None
        for ph, data in sorted_phrases:
            tokens = ph.split()
            # Tier A token check
            if any(tok in TIER_A_TOKENS for tok in tokens):
                continue
            if ph in TIER_B_PHRASES:
                continue
            if len(tokens) < 2:
                continue
            if len(tokens) > 3:
                continue
            primary = ph
            primary_data = data
            break
        if primary is None:
            continue
        score = primary_data['score']
        title_tuple = (primary, None)
        if primary in new_survivors:
            existing_score = new_survivors[primary][3]
            if score > existing_score:
                new_survivors[primary] = (cid, final_fps[cid], title_tuple, score)
        else:
            new_survivors[primary] = (cid, final_fps[cid], title_tuple, score)
    # Write human-review report
    report_path = wiki_dir / '_retitle_report_seed42.md'
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w') as f:
        f.write("# Retitling Report (seed 42)\n\n")
        f.write(f"**Total promoted clusters:** {len(promoted_cids)}\n")
        f.write(f"**New unique titles after dedup:** {len(new_survivors)}\n\n")
        # Sort titles alphabetically
        for title in sorted(new_survivors.keys()):
            cid, fp, title_tuple, score = new_survivors[title]
            idxs = final_clusters[cid]
            convs = len(set(chunks[i]['conv_id'] for i in idxs))
            centroid = fp['centroid']
            # centroid cohesion: mean sim of all windows to centroid
            all_sims = []
            for i in idxs:
                emb = embs[i]
                cos = np.dot(emb, centroid) / (np.linalg.norm(emb) * np.linalg.norm(centroid) + 1e-12)
                all_sims.append(cos)
            cohesion = float(np.mean(all_sims)) if all_sims else 0.0
            # nearest other cluster
            nearest_sim = 0.0
            nearest_cid = None
            for oid in promoted_cids:
                if oid == cid:
                    continue
                ocent = final_fps[oid]['centroid']
                cos = np.dot(centroid, ocent) / (np.linalg.norm(centroid) * np.linalg.norm(ocent) + 1e-12)
                if cos > nearest_sim:
                    nearest_sim = cos
                    nearest_cid = oid
            # top snippets (by similarity)
            win_sims = []
            for i in idxs:
                emb = embs[i]
                cos = np.dot(emb, centroid) / (np.linalg.norm(emb) * np.linalg.norm(centroid) + 1e-12)
                win_sims.append((i, cos))
            win_sims.sort(key=lambda x: -x[1])
            top5 = win_sims[:5]
            # alternates: next 4 best phrases from candidates after primary
            sorted_ph_names = [ph for ph, _ in sorted(cluster_candidates[cid].items(), key=lambda x: -x[1]['score'])]
            # remove primary
            alts = [p for p in sorted_ph_names if p != title][:4]
            # Write entry
            f.write(f"## {title}\n\n")
            f.write(f"- **Cluster ID:** {cid}\n")
            f.write(f"- **Old title:** (original)\n")
            f.write(f"- **Proposed title:** {title}\n")
            f.write(f"- **Alternatives:** {', '.join(alts)}\n")
            f.write(f"- **Metrics:**\n")
            f.write(f"  - size: {len(idxs)} windows\n")
            f.write(f"  - conversations: {convs}\n")
            f.write(f"  - centroid cohesion: {cohesion:.3f}\n")
            f.write(f"  - nearest cluster: {nearest_cid} (sim {nearest_sim:.3f})\n")
            f.write(f"- **Top snippets:**\n")
            for i, sim in top5:
                c = chunks[i]
                dt = datetime.fromtimestamp(c['timestamp']).strftime('%Y-%m-%d') if c['timestamp'] else 'unknown'
                snippet_text = c['text'][:200].replace('\n',' ')
                f.write(f"  - [{sim:.3f}] {snippet_text} (conv:{c['conv_id']} {dt})\n")
            f.write("\n")
    print(f"Retitling report written: {report_path}")
    return new_survivors

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        with open('/home/crepe10o/.openclaw/workspace/alexandria_crash.log', 'a') as f:
            f.write(f"[CRASH] {datetime.now().isoformat()}\n")
            f.write(traceback.format_exc())
            f.write("\n")
        raise
