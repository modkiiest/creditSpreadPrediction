import React from "react";
export const Button = ({variant, className, ...p}: any) =>
  <button {...p} className={(variant==="outline"?"border ":"") + "px-3 py-2 rounded " + (className||"")} />;
