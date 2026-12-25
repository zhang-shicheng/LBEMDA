from pathlib import Path
import csv,collections,json,xml.etree.ElementTree as ET,hashlib,re
import sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
def normal(s):return ' '.join(s.split()).casefold()
def output(name,items):
 with (p/name).open('w',newline='',encoding='utf-8-sig') as fp:
  out=csv.DictWriter(fp,fieldnames=items[0].keys());out.writeheader();out.writerows(items)
rows=list(csv.DictReader((p/'labels.csv').open(encoding='utf-8-sig')))
names=set(normal(x['microbe_name']) for x in rows)
assert len(rows)==408 and len(names)==279
queries=p/'queries'
groups=json.loads((queries/'groups.json').read_text())
assert names<={k for file,terms,ids in groups for k in terms}
for file,terms,ids in groups:
 r=json.loads((queries/file).read_bytes())['esearchresult']
 assert len(ids)==int(r['count']) and ids==r['idlist']
lookup=collections.defaultdict(list); records={}
for src in sorted(queries.glob('r*.xml')):
 for node in ET.parse(src).getroot().findall('Taxon'):
  tid=node.findtext('TaxId');sc=node.findtext('ScientificName');rank=node.findtext('Rank')
  if tid in records:assert records[tid][:2]==(sc,rank);continue
  records[tid]=(sc,rank,src.name)
  lookup[normal(sc)].append((tid,'ScientificName',sc))
  for x in node.findall('OtherNames/*'):
   n=x.findtext('DispName') if x.tag=='Name' else x.text
   if n:lookup[normal(n)].append((tid,x.findtext('ClassCDE') if x.tag=='Name' else x.tag,n))
assert {t for _,_,ids in groups for t in ids}<=set(records)
accepted=['ScientificName','Synonym','EquivalentName','CommonName','GenbankCommonName','Acronym','misspelling']
# Examine only the author-qualified synonym entries for these five historical binomials.
author={'actinobacillus actinomycetemcomitans':'714','bacteroides vulgatus':'821','candida parapsilosis':'5480','mycobacterium smegmatis':'1772','pichia anomala':'4927'}
# Context only. These are never counted as unique name matches.
manual={'acinetobacter oleiovorans':('1148157','spelling candidate'),'enterobacter ludwigi':('299767','spelling candidate'),'shigella sonneii':('624','spelling candidate'),'hepatitis b virus d':('2847137','possible genotype shorthand'),'hepatitis b virus f':('2847139','possible genotype shorthand'),'human coronavirus strain nl63':('277944','possible wording variant'),'mammarenavirus lymphocytic choriomeningitis virus':('3052303','possible wording variant'),'simian vacuolating virus 40':('1891767','possible historical name'),'john cunningham virus':('10632','possible expanded acronym'),'escherichia coli o6:h1 (strain cft073 / atcc 700928 / upec)':('199310','shared strain code only'),'streptococcus pneumoniae serotype 4':('1313','species context only'),'bacillus spp.':('1386','genus only'),'candida spp.':('5475','genus only')}
for k in names:
 if k.startswith('middle ') and not lookup[k]:manual[k]=('1335626','possible wording variant')
def match(k):
 h=sorted((x for x in lookup[k] if x[1] in accepted),key=lambda x:accepted.index(x[1]))
 if len({item[0] for item in h})>1:return 'unresolved','','Multiple TaxIDs',''
 if h:
  tid,cl,term=h[0]
  return ('scientific' if cl=='ScientificName' else 'misspelling' if cl=='misspelling' else 'secondary'),tid,cl,term
 if k in author:
  t=author[k]
  hits=[n for a,l in lookup.items() if a.startswith(k+' ') for v,c,n in l if v==t and c=='Synonym']
  assert len(hits)==1
  return 'qualified_synonym',t,'Synonym with author citation',hits[0]
 return 'unresolved','','No accepted match',''
table=[]
for row in rows:
 k=normal(row['microbe_name']);status,t,cl,term=match(k)
 ctx,reason=manual.get(k,('',''))
 if k=='firmicutes':reason='At least two higher taxa share the name. No unique ID assigned.'
 elif k in ['mixed culture of bacteria','mixed culture of bacteria and fungus','coagulase- negative staphylococci','enteric bacteria and other eubacteria']:reason='Group or mixture. No single taxon inferred.'
 elif k=='dihydropteroate synthase type-1':reason='Protein label. No organism inferred.'
 elif k in ['streptococcus epidermidis','streptomyces gordonii']:reason='Do not substitute another genus on spelling alone.'
 elif status=='unresolved' and not reason:reason='Source record required. No automatic correction.'
 elif status=='misspelling':reason='NCBI misspelling entry. Original sample identity unverified.'
 elif re.search(r'\bspp?\.',k):reason='Unspecified organism or isolate label. Do not infer named species.'
 elif t and records[t][1]=='genus':reason='Genus only.'
 elif t and records[t][0].lower().startswith('unidentified'):reason='Unidentified organism.'
 name,rank,src=records.get(t,('','',''))
 ref=t or ctx
 tab=dict(dataset=row['dataset'],id=row['microbe_id'],label=row['microbe_name'],status=status,name_class=cl,matched_text=term,name_taxid=t,scientific_name=name,rank=rank,context_only_taxid=ctx,context_only_name=records[ctx][0] if ctx else '',note=reason,shared_within_dataset='',excluded_S26=int(bool(int(row['flag_S24']) or int(row['shared_S14_reference']))),source_xml=records[ref][2] if ref else '',reference_url='https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id='+ref if ref else '',prior_exact_taxid=row['scientific_name_match_taxid'])
 table.append(tab)
dup=collections.defaultdict(list)
for r in table:
 if r['name_taxid']:dup[r['dataset'],r['name_taxid']].append(r)
pairs=[]
for (ds,t),lst in dup.items():
 if len(lst)<2:continue
 for x in lst:x['shared_within_dataset']=', '.join(y['id'] for y in lst if x!=y)
 pairs.append(dict(dataset=ds,taxid=t,ids=' / '.join(x['id'] for x in lst),original_labels=' / '.join(x['label'] for x in lst),name_classes=' / '.join(x['name_class'] for x in lst),all_excluded_in_S26=int(all(x['excluded_S26'] for x in lst)),reference=lst[0]['reference_url']))
output('crosswalk.csv',table);output('shared_IDs.csv',pairs)
def tally(block):return dict(collections.Counter(r['status'] for r in block))
counts={ds:tally([r for r in table if r['dataset']==ds]) for ds in ['mdad','abiofilm','drugvirus']}
one={normal(x['label']):x for x in table}
old=set(normal(r['microbe_name']) for r in rows if not r['scientific_name_match_taxid'] or int(r['flag_S24']) or int(r['shared_S14_reference']))
assert len(old)==162
summary=dict(datasets=counts,all_rows=tally(table),distinct=tally(one.values()),prior_162=tally([one[k] for k in old]),shared_groups=dict(collections.Counter(x['dataset'] for x in pairs)),query_terms=len(names),retrieved_taxids=len(records))
(p/'counts.json').write_text(json.dumps(summary,indent=2,sort_keys=True),encoding='utf8')
print(summary)
print('unresolved',sorted(k for k,r in one.items() if r['status']=='unresolved'))
print('prior conflicts',[(x['label'],x['prior_exact_taxid'],x['name_taxid']) for x in table if x['prior_exact_taxid'] and x['prior_exact_taxid']!=x['name_taxid']])
