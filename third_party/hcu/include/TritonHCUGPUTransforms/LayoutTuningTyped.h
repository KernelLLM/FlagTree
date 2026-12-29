// Explicit dtype24, axis4 and semantic current-layout scorer. No seed input.
#ifndef TRITON_HCU_LAYOUT_TUNING_TYPED_H
#define TRITON_HCU_LAYOUT_TUNING_TYPED_H
#include "TritonHCUGPUTransforms/LayoutTuningContext.h"
#include <istream>
#include <numeric>
#include <set>
namespace layoutdp {
inline constexpr const char *typedPolicy = "current-layout-typed-v37";
struct TypedModel {
  std::string id, target;
  unsigned families=0, dtypes=0;
  std::vector<double> center, scale, productCenter, productScale, axisCenter, axisScale,
    sparseCenter, sparseScale, widthProductCenter, widthProductScale, theta;
  std::vector<unsigned> widthIds;
  double widthCenter=0, widthScale=1, radiusSquared=0;
  std::vector<double> guardCenter, guardScale, lower, upper, contextLower, contextUpper, axisLower, axisUpper;
  std::vector<std::vector<double>> points, basis;
};
inline bool readTypedModel(std::istream &in, TypedModel &m) {
  std::string magic;unsigned nwidth,npoints,nbasis;
  if (!(in>>magic>>m.id>>m.target>>m.families>>m.dtypes>>nwidth>>npoints>>nbasis) ||
      magic!="typed_current_v37" || !m.families || m.families>255 || !m.dtypes || m.dtypes>7 ||
      nwidth>88 || !npoints || npoints>4096 || nbasis>88) return false;
  auto vector=[&](std::vector<double> &v,unsigned n,bool positive=false){
    v.resize(n);for(double &x:v) if(!(in>>x)||!std::isfinite(x)||(positive&&x<=0))return false;return true;};
  m.widthIds.resize(nwidth);std::set<unsigned> ids;
  for(auto &i:m.widthIds)if(!(in>>i)||i>=88||!ids.insert(i).second)return false;
  if(!vector(m.center,110)||!vector(m.scale,110,true)||!vector(m.productCenter,528)||!vector(m.productScale,528,true)||
     !vector(m.axisCenter,4)||!vector(m.axisScale,4,true)||!vector(m.sparseCenter,16)||!vector(m.sparseScale,16,true)||
     !(in>>m.widthCenter>>m.widthScale)||!std::isfinite(m.widthCenter)||!std::isfinite(m.widthScale)||m.widthScale<=0||
     !vector(m.widthProductCenter,nwidth)||!vector(m.widthProductScale,nwidth,true)||!vector(m.theta,654+nwidth)||
     !vector(m.guardCenter,88)||!vector(m.guardScale,88,true)||!vector(m.lower,88)||!vector(m.upper,88)||
     !vector(m.contextLower,24)||!vector(m.contextUpper,24)||!vector(m.axisLower,4)||!vector(m.axisUpper,4)||
     !(in>>m.radiusSquared)||!std::isfinite(m.radiusSquared)||m.radiusSquared<0)return false;
  for(unsigned i=0;i<88;++i)if(m.lower[i]>m.upper[i])return false;
  for(unsigned i=0;i<24;++i)if(m.contextLower[i]>m.contextUpper[i])return false;
  for(unsigned i=0;i<4;++i)if(m.axisLower[i]>m.axisUpper[i])return false;
  m.points.resize(npoints);m.basis.resize(nbasis);
  for(auto &p:m.points)if(!vector(p,88))return false;
  for(auto &b:m.basis)if(!vector(b,88))return false;
  for(unsigned i=0;i<nbasis;++i)for(unsigned j=0;j<=i;++j){
    double d=std::inner_product(m.basis[i].begin(),m.basis[i].end(),m.basis[j].begin(),0.);
    if(std::abs(d-(i==j?1.:0.))>1.e-8)return false;}
  std::string trailing;if(in>>trailing)return false;
  return true;
}
inline CandidateSupport assessTyped(const TypedModel &m,const std::vector<double>&base,
    const std::vector<double>&context,const std::vector<double>&axis,const std::string &family,
    unsigned dtype,double &prediction,double &raw) {
  CandidateSupport out;prediction=raw=std::numeric_limits<double>::infinity();
  auto fail=[&](const char*s){out.reason=s;return out;};
  if(base.size()!=88||context.size()!=24||axis.size()!=4)return fail("unknown-typed-inputs");
  if(!(m.families&workloadFamilyBit(family)))return fail("unsupported-family");
  if(!(m.dtypes&dtype))return fail("input-dtype-not-trained");
  for(const auto *v:{&base,&context,&axis})for(double x:*v)if(!std::isfinite(x))return fail("nonfinite-typed-inputs");
  std::vector<double> z(110),az(4),x;
  for(unsigned i=0;i<110;++i)z[i]=((i<88?base[i]:context[i-88])-m.center[i])/m.scale[i];
  for(unsigned i=0;i<4;++i)az[i]=(axis[i]-m.axisCenter[i])/m.axisScale[i];
  x=z;
  for(unsigned j=0;j<88;++j)for(unsigned k=0;k<6;++k){unsigned i=j*6+k;x.push_back((z[j]*z[94+k]-m.productCenter[i])/m.productScale[i]);}
  unsigned t=0;for(unsigned j:{5u,6u,10u,14u,44u,66u,55u,77u})for(unsigned k:{0u,1u}){
    x.push_back((z[j]*az[k]-m.sparseCenter[t])/m.sparseScale[t]);++t;}
  double width=(context[23]-m.widthCenter)/m.widthScale;
  for(unsigned i=0;i<m.widthIds.size();++i)x.push_back((z[m.widthIds[i]]*width-m.widthProductCenter[i])/m.widthProductScale[i]);
  raw=std::inner_product(x.begin(),x.end(),m.theta.begin(),0.);
  if(!std::isfinite(raw))return fail("nonfinite-score");
  for(unsigned i=0;i<24;++i)if(context[i]<m.contextLower[i]-1.e-10||context[i]>m.contextUpper[i]+1.e-10)return fail("context-outside-bounds");
  std::vector<double> p(88),residual;
  for(unsigned i=0;i<88;++i){p[i]=(base[i]-m.guardCenter[i])/m.guardScale[i];
    if(p[i]<m.lower[i]-1.e-10||p[i]>m.upper[i]+1.e-10)return fail("candidate-outside-box");}
  residual=p;
  for(const auto &b:m.basis){double a=std::inner_product(p.begin(),p.end(),b.begin(),0.);for(unsigned i=0;i<88;++i)residual[i]-=a*b[i];}
  out.residualSquared=std::inner_product(residual.begin(),residual.end(),residual.begin(),0.);
  if(out.residualSquared>1.e-8+1.e-10)return fail("outside-affine-support");
  out.distanceSquared=std::numeric_limits<double>::infinity();
  for(const auto &r:m.points){double d=0;for(unsigned i=0;i<88;++i)d+=(r[i]-p[i])*(r[i]-p[i]);out.distanceSquared=std::min(out.distanceSquared,d);}
  if(out.distanceSquared>m.radiusSquared+1.e-10)return fail("outside-neighborhood");
  for(unsigned i=0;i<4;++i)if(axis[i]<m.axisLower[i]-1.e-10||axis[i]>m.axisUpper[i]+1.e-10)return fail("axis-context-outside-bounds");
  prediction=raw;out.accepted=true;out.reason="supported";return out;
}
} // namespace layoutdp
#endif
