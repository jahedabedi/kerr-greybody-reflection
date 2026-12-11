# Julia 1.10+, standard library only. Pass the path to the Letter source directory.
using LinearAlgebra, Printf
setprecision(256)
const data = joinpath(only(ARGS),"calculations","data")
function rows(name)
    lines = readlines(joinpath(data, name*".csv"))
    keys = split(first(lines), ',')
    [Dict(zip(keys,split(line,',';keepempty=true))) for line in lines[2:end]]
end
val(s) = parse(BigFloat,s)
const fluxes = Dict{BigFloat,Dict{Int,BigFloat}}()
for r in rows("mp_benchmark")
    r["l"] == r["m"] == "2" || continue
    get!(fluxes,val(r["j"]),Dict())[parse(Int,r["2Mw"])] = val(r["ln_1mGamma_mp"])
end
rapid = rows("rapid_spin")
jfast = val("0.998")
fluxes[jfast] = Dict(parse(Int,r["x"])=>val(r["lnR"]) for r in rapid)
D(j) = 3big(pi)/2+j+acos(j)/sqrt(1-j^2)
Bhawking(j) = 2big(pi)*(1+inv(sqrt(1-j^2)))
leading(j,x) = log(9big(pi)/4096)-10log(j)+4j*acos(j)/sqrt(1-j^2)-5log(big(x)/2)-2D(j)*x
design(xs) = hcat(ones(BigFloat,length(xs)), -BigFloat.(xs), -log.(BigFloat.(xs)))
fit(f,xs) = design(xs)\[f[x] for x in xs]
predict(fit,x) = only(design([x])*fit)
println("j  Bwide  pwide  Bhigh  phigh  2D  BH  dBrel  absHold70  BcorrRel  pcorr")
for (j,f) in sort(collect(fluxes),by=first)
    mid = j == jfast ? 24 : 20
    wide,high = fit(f,[mid,40,85]), fit(f,[40,70,85])
    corr = fit(Dict(x=>(y-37/(6j*x)) for (x,y) in f),[40,70,85])
    @printf("%.3f %.8f %.8f %.8f %.8f %.8f %.8f %.8g %.8g %.8g %.8f\n",
            j,wide[2],wide[3],high[2],high[3],2D(j),Bhawking(j),abs(high[2]/(2D(j))-1),
            abs(f[70]-predict(wide,70)),abs(corr[2]/(2D(j))-1),corr[3])
end
f=fluxes[jfast]
for B in (2D(jfast), Bhawking(jfast))
    p=(f[40]-f[85]-45B)/log(big(85)/40)
    e=f[70]-(f[40]-30B-p*log(big(70)/40))
    @printf("fixed B %.10f  power %.10f  held-out log residual %+.10f  decades %+.10f\n",B,p,e,e/log(big(10)))
end
@printf("ratio fitted %.10f  predicted %.10f  dT percent %.10f\n",Bhawking(jfast)/fit(f,[40,70,85])[2],Bhawking(jfast)/(2D(jfast)),100*(1-2big(pi)/(3big(pi)/2+2)))
@printf("x=85  model %.10f  raw residual %.10f  corrected %.10f  obs/model %.10f\n",leading(jfast,85),f[85]-leading(jfast,85),f[85]-leading(jfast,85)-37/(6jfast*85),exp(f[85]-leading(jfast,85)))
@printf("measured decades %.8f  Hawking decades %.8f\n",(f[12]-f[85])/log(big(10)),73Bhawking(jfast)/log(big(10)))
for key in ["change","flux_difference","angular_difference"]
    println("archived max ",key," ",Float64(maximum(r->abs(val(r[key])),rapid)))
end
for key in ["real_minus_1","real_minus_2"]
    println("archived max ",key," ",Float64(maximum(r->abs(val(r[key])),rows("rapid_spin_contour"))))
end
windows=Dict((val(r["j"]),val(r["k"]))=>val(r["lnP_win"]) for r in rows("kerr_far_tail_window") if r["l"]==r["m"]=="2")
for j in sort(unique(first.(keys(windows))))
    err=abs(windows[j,1000]-windows[j,700]+5log(big(1000)/700))/(600D(j))
    @printf("scaled endpoints %.2f %.8g\n",j,err)
end
modes=Dict(parse(Int,r["m"])=>val(r["lnR"]) for r in rows("new_real_refined") if parse(Int,r["k"])==100)
L3,L4=modes[4]-modes[3],modes[5]-modes[4]
j=val(".8")
@printf("three modes  first-order %.9f L3 %.9f L4 %.9f triplet %.9f\n",2j*acos(j)/sqrt(1-j^2)+5big(1)/40,L3,L4,exp(L4-L3))
ratios=rows("mode_ratios")
for (win,real) in [("archive-window","archive-real"),("new-window-2","new-real")]
    diffs=BigFloat[]
    for w in filter(r->r["method"]==win,ratios), r in filter(r->r["method"]==real,ratios)
        (w["c"],w["m"])==(r["c"],r["m"]) || continue
        for key in ["c_times_L_minus_A","c_times_K"]
            (isempty(w[key]) || isempty(r[key])) && continue
            push!(diffs,abs(val(r[key])-val(w[key])))
        end
    end
    println("max plotted ordinate overlap ",win," ",Float64(maximum(diffs)))
end
println("Independent radial grid (from fluxes.csv adjacent to this script)")
independent = Dict{Tuple{BigFloat,Int,Int},BigFloat}()
for row in readlines(joinpath(@__DIR__,"fluxes.csv"))[2:end]
    sj,sx,sm,base,ref = split(row,',')
    independent[(val(sj),parse(Int,sx),parse(Int,sm))] = val(ref)
end
bench = Dict((val(r["j"]),parse(Int,r["2Mw"]),parse(Int,r["m"]))=>val(r["ln_1mGamma_mp"]) for r in rows("mp_benchmark") if r["l"]==r["m"])
merge!(bench,Dict((jfast,parse(Int,r["x"]),2)=>val(r["lnR"]) for r in rapid))
merge!(bench,Dict((val(r["j"]),parse(Int,r["k"]),parse(Int,r["m"]))=>val(r["lnR"]) for r in rows("new_real_refined")))
common=intersect(keys(bench),keys(independent))
println("unscaled benchmarks compared ",length(common)," max log discrepancy ",Float64(maximum(k->abs(bench[k]-independent[k]),common)))
for x in (85,160,320,700,1000)
    c=jfast*x/2
    residual=independent[jfast,x,2]-leading(jfast,x)
    @printf("new j=.998  x=%d  c*residual %.8f  corrected residual %.9g\n",x,c*residual,residual-37/(12c))
end
newfit=fit(Dict(x=>independent[jfast,x,2] for x in (320,700,1000)),[320,700,1000])
@printf("free high-frequency check B %.10f p %.8f\n",newfit[2],newfit[3])
discrepancies=[abs(independent[j,x,2]-(windows[j,x]-2D(j)*x))
               for j in sort(unique(first.(keys(windows)))) for x in (700,1000)]
println("max of ten reconstructed scaled-window discrepancies ",Float64(maximum(discrepancies)))
