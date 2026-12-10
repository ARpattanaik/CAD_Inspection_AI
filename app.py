from __future__ import annotations
import json
from pathlib import Path
import cv2
import pandas as pd
import streamlit as st
import yaml

from src.dataset_loader import discover_dataset
from src.inspection_engine import export, inspect

st.set_page_config(page_title='CADInspect AI', page_icon='◈', layout='wide')
try: st.markdown(f'<style>{Path("assets/styles.css").read_text()}</style>',unsafe_allow_html=True)
except FileNotFoundError: pass

@st.cache_data(show_spinner=False)
def samples(): return discover_dataset('AI_sample_CAD')
@st.cache_resource(show_spinner=False)
def configuration(): return yaml.safe_load(Path('config.yaml').read_text())

def image(bgr, caption): st.image(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),caption=caption,use_container_width=True)

items=samples(); cfg=configuration()
st.sidebar.title('CADInspect AI')
page=st.sidebar.radio('Workspace',['Overview','Assembly Inspection','Component Explorer','Registration Diagnostics','Batch Inspection','System Architecture'])
if not items:
 st.error('No valid assembly groups discovered beneath AI_sample_CAD.'); st.stop()
if page=='Overview':
 st.title('Intelligent Visual Assembly Inspection')
 st.markdown('The root inspection compares actual real photographs after CAD mask mapping. Each component gets a measured status and an evidence card.')
 a,b,c=st.columns(3); a.metric('Assemblies discovered',len(items)); b.metric('Real photos discovered',sum(len(x.real_paths) for x in items)); c.metric('Mapped components',sum(len(x.components) for x in items))
 st.subheader('Working pipeline'); st.code('Indexed CAD masks → reference mapping → identity real-image alignment → component difference and structure → evidence report')
 st.info('Important: matching confidence is an evidence score, not a calibrated probability. Large viewpoint changes are reported as UNCERTAIN.')
elif page in ['Assembly Inspection','Component Explorer','Registration Diagnostics']:
 choice=st.sidebar.selectbox('Assembly',items,format_func=lambda x:x.identifier); photo=st.sidebar.selectbox('Real image',choice.real_paths,format_func=lambda x:x.name)
 present=st.sidebar.slider('Present threshold',.1,.9,float(cfg['detection']['present_threshold']),.01); absent=st.sidebar.slider('Absent threshold',.01,.5,float(cfg['detection']['absent_threshold']),.01)
 key=(choice.identifier,photo.name,present,absent)
 if st.sidebar.button('Run Inspection',type='primary') or st.session_state.get('last_key')!=key:
  with st.spinner('Registering CAD and extracting visual evidence…'):
   st.session_state.last=inspect(choice,photo,cfg['registration']|cfg['detection']|{'present_threshold':present,'absent_threshold':absent})
   st.session_state.last_key=key
 result=st.session_state.last
 if page=='Assembly Inspection':
  st.title(f'CADInspect AI | {result.sample.identifier} / {result.real_path.name}')
  st.caption(f'Inspection mode: {result.inspection_method}')
  r=result.components; counts={s:sum(x.status==s for x in r) for s in ['PRESENT','ABSENT','NOT_VISIBLE','UNCERTAIN']};visible=len(r)-counts['NOT_VISIBLE'];verified=counts['PRESENT']+counts['ABSENT']
  cols=st.columns(7)
  values=[len(r),visible,counts['PRESENT'],counts['ABSENT'],counts['NOT_VISIBLE'],counts['UNCERTAIN'],f'{100*verified/visible:.1f}%' if visible else 'N/A']
  for col,label,value in zip(cols,['CAD parts','Visible','Present','Missing','Not visible','Uncertain','Coverage'],values):col.metric(label,value)
  completeness=f"{100*counts['PRESENT']/verified:.1f}%" if verified else 'N/A'
  st.caption(f"Verified completeness: {completeness} of classified visible parts. Processing {result.elapsed_s:.2f}s.")
  output=Path('outputs/dashboard_preview')/result.sample.identifier/result.real_path.stem; report=export(result,output)
  cols=st.columns(3)
  cols[0].image(str(output/'annotated_cad.png'),caption='CAD reference')
  if result.reference is not None:image_col=cols[1];image_col.image(cv2.cvtColor(result.reference,cv2.COLOR_BGR2RGB),caption='Complete real reference',use_container_width=True)
  else:cols[1].info('No same-view real reference available')
  cols[2].image(str(output/'annotated_real.png'),caption='Inspected real photograph')
  st.subheader('Missing components')
  missing=[x for x in r if x.status=='ABSENT']
  if missing:
   for part in missing:
    st.error(f'{part.name}: {part.reason}')
    card=Path('outputs/component_evidence')/result.sample.identifier/result.real_path.stem/f'{part.component_id:02d}_{result.sample.components[part.component_id].stencil_value:02d}.png'
    if card.exists():st.image(str(card),use_container_width=True)
  else:st.info('No component has enough absence evidence in this image.')
  st.subheader('Component results')
  st.dataframe(pd.DataFrame([{'Component':x.name,'Status':x.status,'Score':x.matching_confidence,'Evidence':x.reason} for x in r]),use_container_width=True,hide_index=True)
  st.download_button('Download JSON report',json.dumps(report,indent=2),file_name='inspection_report.json')
  st.download_button('Download CSV report',(output/'inspection_report.csv').read_bytes(),file_name='inspection_report.csv')
 elif page=='Component Explorer':
  st.title('Component explorer')
  table=pd.DataFrame([{'Component':x.name,'Status':x.status,'Matching confidence':x.matching_confidence,'Visible area px':x.visible_area,'Evidence':x.reason} for x in result.components])
  st.dataframe(table,use_container_width=True,hide_index=True)
  selected=st.selectbox('Component',result.components,format_func=lambda x:x.name); st.json({'status':selected.status,'confidence':selected.matching_confidence,'metrics':selected.metrics,'reason':selected.reason,'expected_bbox':selected.expected_bbox})
 elif page=='Registration Diagnostics':
  st.title('Registration diagnostics')
  st.json({'method':result.registration.method,'matches':result.registration.match_count,'inliers':result.registration.inlier_count,'inlier_ratio':result.registration.inlier_ratio,'reprojection_error_px':result.registration.reprojection_error,'reliable':result.registration.reliable,'warning':result.registration.warning})
  st.caption(result.inspection_method)
  if result.registration.matches_image is not None:image(result.registration.matches_image,'CAD-to-reference anchor correspondences')
  if result.registration.reliable:
   output=Path('outputs/dashboard_preview'); export(result,output);st.image(str(output/'registration_overlay.png'),caption='CAD warped over real image')
else:
 st.title(page)
 if page=='Batch Inspection':
  st.write('Batch mode writes reports per supplied real image; no ground-truth labels are supplied, so it reports measurements rather than accuracy.')
  if st.button('Run all images'):
   rows=[]
   for sample in items:
    for photo in sample.real_paths:
     r=inspect(sample,photo,cfg['registration']|cfg['detection']); rows.append({'assembly':sample.identifier,'image':photo.name,'mode':r.inspection_method,'reliable_registration':r.registration.reliable,**{s:sum(x.status==s for x in r.components) for s in ['PRESENT','ABSENT','NOT_VISIBLE','UNCERTAIN']},'seconds':r.elapsed_s})
   st.dataframe(pd.DataFrame(rows),use_container_width=True)
 else:
  st.image('docs/architecture_diagram.svg',caption='Implemented presence/absence system architecture')
  st.markdown(Path('docs/dimensional_verification.md').read_text())
