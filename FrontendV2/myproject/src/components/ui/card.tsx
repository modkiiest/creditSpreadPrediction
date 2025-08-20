import React from "react";
export const Card = (p:any)=> <div {...p} className={"rounded-xl border bg-white " + (p.className||"")} />;
export const CardHeader = (p:any)=> <div {...p} className={"p-4 border-b " + (p.className||"")} />;
export const CardTitle = (p:any)=> <div {...p} className={"font-semibold " + (p.className||"")} />;
export const CardContent = (p:any)=> <div {...p} className={"p-4 " + (p.className||"")} />;
