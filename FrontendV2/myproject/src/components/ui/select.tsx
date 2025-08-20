import React, { createContext, useContext } from "react";

type Ctx = { value?: string; onValueChange?: (v: string) => void };
const SelectCtx = createContext<Ctx>({});

export const Select = ({ value, onValueChange, children }: any) => {
  return (
    <SelectCtx.Provider value={{ value, onValueChange }}>
      <div>{children}</div>
    </SelectCtx.Provider>
  );
};

export const SelectTrigger = ({ children, ...p }: any) => (
  <div {...p} style={{ border: "1px solid #ddd", padding: 8, borderRadius: 6 }}>
    {children}
  </div>
);

export const SelectContent = ({ children, ...p }: any) => (
  <div {...p} style={{ border: "1px solid #eee", padding: 6, borderRadius: 6, marginTop: 6 }}>
    {children}
  </div>
);

export const SelectItem = ({ value, children, onClick, ...p }: any) => {
  const ctx = useContext(SelectCtx);
  return (
    <div
      {...p}
      onClick={(e) => {
        onClick?.(e);
        ctx.onValueChange?.(String(value));
      }}
      style={{ padding: "4px 8px", cursor: "pointer" }}
    >
      {children}
    </div>
  );
};

export const SelectValue = ({ placeholder }: any) => {
  const ctx = useContext(SelectCtx);
  return <span>{ctx.value ?? placeholder ?? "Select..."}</span>;
};
